// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Reader/writer effects: copies, expands, loads, stores, waits and requests.

use super::fpu::*;
use super::scalar::*;
use super::sfpu::*;
/// One copy of a mover segment: the parameter-side byte offset evaluated into a
/// RISC-V register, then the NoC request itself — one request, or one per lane
/// when the index names a base per element.
/// One cb block the reader can fetch as channel runs instead of page by page.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct StripLayout {
    /// Pages the block moves (`Op::CbId::block`).
    pub(super) pages: u32,
    /// Pages of the block on every channel that has one: `pages / banks`. A
    /// block whose pages are not a multiple of the banks leaves the remainder
    /// (`pages % banks`) on the first channels, one more page each.
    pub(super) per_channel: u32,
    /// The open device's enabled DRAM channels. The layout is realized in the
    /// lowering, which reads this from the device, so it is the same count the
    /// launch's argument table names and the mover's page-to-channel step uses.
    pub(super) banks: u32,
}

impl StripLayout {
    /// Pages of the block on `channel`: the whole count, plus the remainder's
    /// extra page, and none past the block's last page.
    fn pages_on(&self, channel: u32) -> u32 {
        if channel >= self.pages {
            0
        } else {
            self.per_channel + u32::from(channel < self.pages % self.banks)
        }
    }

    /// The cb slot the block's first page on `channel` lands on: every earlier
    /// channel's pages, in channel order.
    fn base(&self, channel: u32) -> u32 {
        channel * self.per_channel + channel.min(self.pages % self.banks)
    }
}

/// The strips one program has: the cb layout, the copy that issues the reader's
/// requests, and the page copies the head replaces.
#[derive(Default)]
pub(super) struct Strips {
    pub(super) layouts: BTreeMap<OpId, StripLayout>,
    /// The copy of page 0, which carries the block's first tensor page.
    pub(super) heads: BTreeMap<OpId, Strip>,
    /// The copies of pages 1..pages, whose requests the head issues.
    pub(super) tails: BTreeSet<OpId>,
}

/// The head of one block: where the block starts and how far it runs.
pub(super) struct Strip {
    pub(super) cb: OpId,
    pub(super) src: OpId,
    pub(super) head: OpId,
    pub(super) first: OpId,
    pub(super) layout: StripLayout,
}

/// Is every page of `pages` written by a reader `copy` naming `cb`, with the
/// pages' tensor indices consecutive from page 0's? Only then is a channel's
/// pages one contiguous DRAM run.
///
/// The checks are all refusals to guess: a copy with a span, a non-constant cb
/// page, a page written twice or missing, a source index that is not the last
/// page plus one, or a consumer whose page is not a constant inside the block
/// all leave the block to the page-by-page path.
pub(super) fn strip_run(k: &Kernel, cb: OpId, pages: u32, banks: u32) -> Option<Strip> {
    let mut writes: BTreeMap<u32, (OpId, OpId)> = BTreeMap::new();
    let mut src: Option<OpId> = None;
    for (at, op) in k.ops() {
        match *op {
            Op::Copy { dst, src: parameter, dst_offset, src_offset, shape, ref span, .. } if dst == cb && matches!(*k.at(parameter), Op::Param { .. }) => {
                if !span.is_whole() || !matches!(access_shape(shape), Ok(RegShape::Tile)) {
                    return None;
                }
                let page = u32::try_from(k.const_i32(dst_offset)?).ok()?;
                if page >= pages || writes.insert(page, (at, src_offset)).is_some() {
                    return None;
                }
                if src.is_some_and(|s| s != parameter) {
                    return None;
                }
                src = Some(parameter);
            }
            // Any other producer of the block (a packer `store`, a fan-out, a
            // fill) is not a run this pass can name.
            Op::Store { buffer, .. } | Op::FillCb { cb: buffer, .. } if buffer == cb => {
                return None;
            }
            Op::Expand { src: buffer, .. } | Op::ExpandPull { src: buffer, .. } if buffer == cb => {
                return None;
            }
            // The consumers must name constant pages inside the block; a
            // loop-value page cannot be rewritten to the channel-major slot.
            Op::Load { buffer, offset, .. } | Op::Store { buffer, offset, .. } if buffer == cb => {
                let page = u32::try_from(k.const_i32(offset)?).ok()?;
                if page >= pages {
                    return None;
                }
            }
            Op::Copy { src: buffer, src_offset, .. } if buffer == cb => {
                let page = u32::try_from(k.const_i32(src_offset)?).ok()?;
                if page >= pages {
                    return None;
                }
            }
            _ => {}
        }
    }
    if writes.len() != pages as usize {
        return None;
    }
    let (head, first) = *writes.get(&0)?;
    let src = *src.as_ref()?;
    // Page `p`'s tensor page is page 0's plus `p`: a constant run, or the
    // `add %prev %one` chain the block walk writes.
    let mut previous = first;
    for page in 1..pages {
        let (_, current) = *writes.get(&page)?;
        let folded = match (k.const_i32(first), k.const_i32(current)) {
            (Some(first), Some(current)) => current == first + page as i32,
            _ => false,
        };
        let chained = matches!(
            *k.at(current),
            Op::Binary {
                op: BOp::Add,
                a,
                b,
            } if a == previous && k.const_i32(b) == Some(1)
        );
        if !folded && !chained {
            return None;
        }
        previous = current;
    }
    Some(Strip { cb, src, head, first, layout: StripLayout { pages, per_channel: pages / banks, banks } })
}

/// The cb page a tensor page of a stripped block lands on: the block is laid
/// out channel-major, each channel's pages contiguous from its first slot and
/// in block order. The mapping is relative to the block, so it does not depend
/// on the block's first tensor page (any `banks` consecutive pages cover every
/// channel once).
pub(super) fn strip_slot(layout: &StripLayout, page: u32) -> u32 {
    layout.base(page % layout.banks) + page / layout.banks
}

/// A tensor parameter's page count, from the element count the program declares
/// and the tile page the host allocates it in (`ttMemAlloc`'s page, one tile of
/// the parameter's dtype).
pub(crate) fn param_pages(k: &Kernel, param: OpId) -> Option<u32> {
    let Op::Param { shape, .. } = *k.at(param) else {
        return None;
    };
    let dims = k.dims(shape).ok()?;
    let elements: u64 = dims.iter().map(|&dim| u64::from(dim)).product();
    u32::try_from(elements.div_ceil(u64::from(TILE_ELEMENTS))).ok()
}

/// A tensor parameter's declared element count, for a refusal that names both
/// the declaration and the access.
pub(super) fn param_elements(k: &Kernel, param: OpId) -> Option<u64> {
    let Op::Param { shape, .. } = *k.at(param) else {
        return None;
    };
    let dims = k.dims(shape).ok()?;
    Some(dims.iter().map(|&dim| u64::from(dim)).product())
}

/// The residue modulo `modulus` of a value that folds enough to have one: a
/// constant, an add/sub of residues, or a product with a zero residue. A page
/// index times 32 gives zero, so `page * 32 + row` proves its row even when
/// the page is a loop value; a value the fold cannot reach returns `None`.
pub(super) fn const_residue(k: &Kernel, value: OpId, modulus: i32) -> Option<i32> {
    if let Some(v) = k.const_i32(value) {
        return Some(v.rem_euclid(modulus));
    }
    match *k.op(value)? {
        Op::Binary { op: BOp::Add, a, b } => Some((const_residue(k, a, modulus)? + const_residue(k, b, modulus)?).rem_euclid(modulus)),
        Op::Binary { op: BOp::Sub, a, b } => Some((const_residue(k, a, modulus)? - const_residue(k, b, modulus)?).rem_euclid(modulus)),
        Op::Binary { op: BOp::Mul, a, b } => {
            let (a, b) = (const_residue(k, a, modulus), const_residue(k, b, modulus));
            match (a, b) {
                (Some(0), _) | (_, Some(0)) => Some(0),
                (Some(a), Some(b)) => Some((a * b).rem_euclid(modulus)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn copy_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut Kernel,
    core: Core,
    _at: OpId,
    dst: OpId,
    src: OpId,
    dst_offset: OpId,
    src_offset: OpId,
    access: [Dim; 2],
    span: &Span,
) -> Result<(), ttStatus> {
    let inbound = core == Core::Reader;
    let (buffer, argument, offset, page_offset) = if inbound {
        (dst, src, src_offset, dst_offset)
    } else {
        (src, dst, dst_offset, src_offset)
    };
    let dtype = match *k.at(buffer) {
        Op::CbId { dtype, .. } => dtype,
        _ => {
            eprintln!("libskamandros: {}: copy of {src} -> {dst}: {buffer} is {:?}, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let cb = *plan.cb.get(&buffer).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let index = *param.get(&argument).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    // The index is in access units, so one step is the unit's bytes: the
    // request's length (`bytes`). [`interleaved_address`] derives the parameter
    // page and the byte inside it from the index. A packed unit is a whole tile
    // with its exponent block (bf8) or forced exponent (bf4); every other
    // dtype's unit is `elements * bytes` even when the unit is a row run, which
    // has no `RegShape` of its own.
    let bytes = if dtype.is_packed() {
        crate::dtype::unit_of(access, dtype)?.2
    } else {
        (access[0] * access[1]).checked_mul(dtype.bytes()).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
    };
    // A vector index is one base per element: one request per lane, each base read
    // out of the page the index load copied.
    let lanes = match k.shape(offset) {
        RegShape::Scalar => 1,
        RegShape::Row | RegShape::Column => 32,
        RegShape::Tile => 1024,
        // A copy's index names one lane; a run or block index would be a
        // page list, which a copy's `block n` states instead.
        RegShape::RowRun { .. } | RegShape::Block { .. } => {
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: index {offset} is {:?}, and a copy names one lane",
                ttStatus::TT_TODO_MULTI_LANE,
                k.shape(offset)
            );
            return Err(ttStatus::TT_TODO_MULTI_LANE);
        }
    };
    // A row unit is narrower than the parameter's page, so the copy gathers it
    // from (or scatters it to) the two face rows it occupies. See
    // [`narrow_pair`].
    let unit = crate::dtype::access_shape(access)?;
    let page_shape = match *k.at(buffer) {
        Op::CbId { page, .. } => page,
        _ => {
            eprintln!("libskamandros: {}: copy of {src} -> {dst}: {buffer} is {:?} at the page match, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let (page_unit, _, page_bytes) = crate::dtype::unit_of(page_shape, dtype)?;
    let block = *plan.arg_block.get(index as usize).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    // A row run gathers its `m` rows as two face runs. The rows must share one
    // 16-row face band: the first halves of a band are contiguous, but a run
    // that ends in the next band is not one run per face. The start row is the
    // low five bits of the parameter index (a page is 32 rows), folded here so
    // `page * 32 + row` proves its row even when the page is a loop value.
    if let RegShape::RowRun { m } = unit {
        if lanes != 1 {
            let _ = (src, dst, lanes);
            eprintln!("libskamandros: {}: copy of {src} -> {dst}: a row run names one base, not {lanes} lanes", ttStatus::TT_TODO_MULTI_LANE);
            return Err(ttStatus::TT_TODO_MULTI_LANE);
        }
        if page_unit != RegShape::Tile {
            let _ = (page_unit, page_shape);
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: a row run lands in a tile page, not {page_unit:?}/{page_shape:?}",
                ttStatus::TT_ERROR_ACCESS_SHAPE
            );
            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
        }
        let row = const_residue(k, offset, 32).ok_or_else(|| {
            let _ = offset;
            eprintln!("libskamandros: {}: copy of {src} -> {dst}: row run {m},32 starts at a row that does not fold", ttStatus::TT_ERROR_ACCESS_SHAPE);
            ttStatus::TT_ERROR_ACCESS_SHAPE
        })?;
        if row / 16 != (row + m as i32 - 1) / 16 {
            let _ = (row, m);
            eprintln!("libskamandros: {}: copy of {src} -> {dst}: row run {m},32 at row {row} crosses a 16-row face band", ttStatus::TT_ERROR_ACCESS_SHAPE);
            return Err(ttStatus::TT_ERROR_ACCESS_SHAPE);
        }
    }
    // `copy` is local by definition: DRAM to this core's L1, or this core's L1
    // to DRAM. A fan-out is an `expand` the program wrote, never something this
    // path recovers from the operands.
    // A mover's program has its own counters: `t5` is its NIU base, so the
    // compute roles' counters and its own `a1..a4` are not interchangeable.
    let mut ops = Vec::new();
    let mut pool = Pool::new(&MOVER_POOL);
    // The copy's read plan: its page size and units per page, resolved once
    // here instead of per request (metalium's `dm::ReadPlan`). It dominates
    // every request below, including the lane loop's.
    let requests = RequestPlan::setup(&mut ops, &mut pool, block, bytes)?;
    let planned = Some(&requests);
    // `cores <span>` says which cores issue the request. It is a runtime test over
    // this core's own coordinate, because the program is one text; a whole-grid
    // span emits no test at all, which is what every copy that does not name one
    // gets. See [`span_cond`].
    let inside = span_cond(k, plan, param, loops, &m.cbs, &mut ops, &mut pool, span)?;
    if let Some(cond) = inside {
        ops.push(Op::IfNonZero { cond });
        pool.give(cond);
    }
    let value = pool.take()?;
    // The cb side's offset names a page: `copy 32,32 %ba [i]` fills page `i`
    // of the buffer, which is how eight reads land in eight pages before one
    // `push 8` publishes them (tt-metal's `reader_bmm_tile_layout.cpp:76-113`).
    // A constant page is placed by `cb_page` and a run-time one by
    // `cb_page_reg`; the address is the buffer's base plus that page, so the
    // fifo pointer's position never enters it.
    let page_index = match k.const_i32(page_offset) {
        Some(0) => None,
        Some(_) => Some(page_offset),
        None => None,
    };
    // A **row** unit's offset is the row *inside* the cb (possibly in a later
    // page), and [`row_within`]'s own byte computation already derives the page
    // from it (`n / rows_per_page`). Treating the same offset as a page here
    // made every row past 31 a page offset, so a row unit on a multi-page cb
    // was refused as "two faces inside one page offset". The two readers of
    // `page_offset` must agree on its unit: rows for a row unit, pages for a
    // tile or block.
    let cb_page = if matches!(unit, RegShape::Row | RegShape::RowRun { .. }) {
        None
    } else {
        match page_index {
            Some(index) => match k.const_i32(index) {
                Some(n) if n > 0 => {
                    let n = u32::try_from(n).ok().ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                    Some(n.checked_mul(page_bytes).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?)
                }
                _ => None,
            },
            None => None,
        }
    };
    if lanes == 1 {
        scalar_with(k, &mut ops, param, loops, offset, value, &mut pool, &MOVER_INDEX, plan, &m.cbs)?;
        if matches!(unit, RegShape::Row | RegShape::RowRun { .. }) {
            let run = match unit {
                RegShape::RowRun { m } => m,
                _ => 1,
            };
            // The cb side of a row unit is the *row inside the cb's page*, and
            // a dynamic row (a loop induction, e.g. a cache scatter writing
            // token `t` from row `t` of a 32-row tile) must be turned into that
            // row's byte. It used to be dropped — `None` below — so every
            // request read (or wrote) row 0 and a loop `copy 1,32 dst[%d] =
            // cb[%t]` copied row 0 into all 32 rows, silently
            // (`tests/e2e.rs::a_dynamic_row_copy_reads_every_row`). Only a
            // single-page cb can be addressed this way: `row_within` keeps the
            // row's low five bits, so a page index on top would be lost.
            let cb_row = k.const_i32(page_offset).and_then(|n| u32::try_from(n).ok());
            let cb_lane = match cb_row {
                Some(_) => None,
                None => {
                    let lane = pool.take()?;
                    scalar_with(k, &mut ops, param, loops, page_offset, lane, &mut pool, &MOVER_INDEX, plan, &m.cbs)?;
                    Some(lane)
                }
            };
            let narrowed = narrow_pair(&mut ops, &mut pool, inbound, cb, block, dtype, page_unit, page_bytes, run, value, cb_lane, cb_row, m.target, planned);
            if let Some(lane) = cb_lane {
                pool.give(lane);
            }
            narrowed?;
        } else {
            // `value` is the access's unit index (a tile here); the parameter
            // page it names is derived in [`interleaved_address`] from the
            // argument page, because a page can hold more than one tile (the
            // allocator's page is 4096 and a bf16 tile 2048). It stays
            // unscaled so no whole-tensor byte offset is ever formed.

            // A stated block whose page index is a loop value: the index names
            // the page inside the block, and the reservation's base only moves
            // per circular-buffer operation, so the page is placed by `index * page_bytes`.
            // tt-metal's reader walks a block exactly this way -- one
            // `noc_async_read_page` per tile of `cb_reserve_back`'s block
            // (`reader_bmm_tile_layout.cpp`).
            let mut cb_page_reg = None;
            if k.const_i32(page_offset).is_none() {
                let off = pool.take()?;
                scalar_with(k, &mut ops, param, loops, page_offset, off, &mut pool, &MOVER_INDEX, plan, &m.cbs)?;
                let scale = pool.take()?;
                ops.push(Op::li(scale, page_bytes));
                ops.push(Op::i_arith(IOp::Mul, off, off, scale));
                pool.give(scale);
                cb_page_reg = Some(off);
            }
            emit_request(&mut ops, &mut pool, inbound, cb, block, bytes, value, None, None, m.target, cb_page, cb_page_reg, planned)?;
            if let Some(off) = cb_page_reg {
                pool.give(off);
            }
        }
    } else {
        let (page, el) = index_page(k, plan, &m.cbs, offset)?;
        // The lane loop is one more nesting level, so it takes the next counter
        // pair: a lane copy deep inside two program loops does not fit.
        let (counter, _) = *MOVER_PAIRS.get(loops.len()).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
        ops.push(Op::Loop { count: lanes });
        // This lane's base: the index page's element, in units of the access.
        let base = pool.take()?;
        let scale = pool.take()?;
        ops.push(Op::li(base, page));
        ops.push(Op::li(scale, el));
        ops.push(Op::i_arith(IOp::Mul, scale, counter, scale));
        ops.push(Op::i_arith(IOp::Add, base, base, scale));
        ops.push(Op::lw(value, base, 0));
        pool.give(base);
        if matches!(unit, RegShape::Row | RegShape::RowRun { .. }) {
            pool.give(scale);
            let run = match unit {
                RegShape::RowRun { m } => m,
                _ => 1,
            };
            narrow_pair(&mut ops, &mut pool, inbound, cb, block, dtype, page_unit, page_bytes, run, value, Some(counter), None, m.target, planned)?;
        } else {
            // As in the scalar path, `value` is the tile's unit index: the
            // page and its inside byte are derived in [`interleaved_address`],
            // so no whole-tensor byte offset is formed here.
            pool.give(scale);
            emit_request(&mut ops, &mut pool, inbound, cb, block, bytes, value, None, None, m.target, None, None, planned)?;
        }
        ops.push(Op::EndLoop);
    }
    pool.give(value);
    if inside.is_some() {
        ops.push(Op::EndIf);
    }
    for op in ops {
        m.push(core, op);
    }
    Ok(())
}

/// `inside = this core is in `span``, as a register, or `None` when the span is
/// the whole grid and there is nothing to test.
///
/// The test is per axis and unsigned-safe because coordinates are small and
/// non-negative: `At(v)` is one equality, and `Range(a, b)` is `!(mine < a) &&
/// (mine < b)`, two signed compares against small literals. It uses registers
/// only — a copy has no site block to spill into, and a span names at most two
/// bounds — and gives every register back except the one it returns.
/// One stripped block as the reader's program: one request per channel, of the
/// channel's whole run, into the block's channel-major pages.
///
/// The requests are tt-metal's contiguous run (`num_contiguous_pages`,
/// `tensor_accessor.h:181-222`; `ShardPagesAddressIterator` steps a page by the
/// aligned page size, `shard_pages_address_iterator.h:83-92`), not one request
/// a page. The whole block is issued before the cb's single `push`, whose
/// `readsflushed` is the one barrier (`noc_async_read_barrier`,
/// `dataflow_api.h:1921-1934`). [`emit_request`] still resolves each run's
/// first page through the launch's bank table, so the address arithmetic keeps
/// tt-metal's `get_addr` shape: the page picks the channel and its stripe,
/// then the page size scales the stripe (`dataflow_api_addrgen.h:289-303`).
pub(super) fn strip_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut Kernel,
    strip: &Strip,
    access: [Dim; 2],
) -> Result<(), ttStatus> {
    let cb = *plan.cb.get(&strip.cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let index = *param.get(&strip.src).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    let block = *plan.arg_block.get(index as usize).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    let (dtype, page) = match *k.at(strip.cb) {
        Op::CbId { dtype, page, .. } => (dtype, page),
        _ => return Err(ttStatus::TT_ERROR_NOT_A_BUFFER),
    };
    let (_, _, page_bytes) = unit_of(page, dtype)?;
    let bytes = crate::dtype::unit_of(access, dtype)?.2;
    if bytes != page_bytes {
        // A strip moves whole pages; a narrower access is not a long request.
        return Err(crate::status::internal_bug("lower: a stripped block's copy is not one page"));
    }
    let mut ops = Vec::new();
    let mut pool = Pool::new(&MOVER_POOL);
    let target = m.target;
    let first = pool.take()?;
    scalar_with(k, &mut ops, param, loops, strip.first, first, &mut pool, &MOVER_INDEX, plan, &m.cbs)?;
    // The NIU takes at most `MAX_REQUEST_BYTES` per request, so a channel's run
    // is split at whole pages: tt-metal's `async_write_multicast` splits its
    // block the same way (`noc_async_write_multicast_impl`).
    let max_pages = (tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES / page_bytes).max(1);
    for channel in 0..strip.layout.banks {
        // A block of fewer pages than channels leaves some channels with no
        // page: there is no request to issue for them.
        let on_channel = strip.layout.pages_on(channel);
        let chunks = on_channel.div_ceil(max_pages);
        for part in 0..chunks {
            let at = part * max_pages;
            let pages = (on_channel - at).min(max_pages);
            // The channel's pages are the tensor pages `first + channel` and
            // every banks-th page after it; they are contiguous in DRAM, so one
            // request of `pages` pages reads the run.
            let value = pool.take()?;
            let step = pool.take()?;
            ops.push(Op::li(step, channel + at * strip.layout.banks));
            ops.push(Op::i_arith(IOp::Add, value, first, step));
            pool.give(step);
            let slot = (strip.layout.base(channel) + at).checked_mul(page_bytes).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            emit_request(&mut ops, &mut pool, true, cb, block, pages * page_bytes, value, Some(reg::ZERO), None, target, Some(slot), None, None)?;
            pool.give(value);
        }
    }
    pool.give(first);
    for op in ops {
        m.push(Core::Reader, op);
    }
    Ok(())
}

pub(super) fn span_cond(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    span: &Span,
) -> Result<Option<u8>, ttStatus> {
    let mut cond: Option<u8> = None;
    for (axis, extent) in [(0u8, span.x()), (1u8, span.y())] {
        let Some(extent) = (!matches!(extent, Extent::Whole)).then_some(extent) else {
            continue;
        };
        let mine = pool.take()?;
        ops.push(Op::LoadCoord { reg: mine, axis });
        match extent {
            Extent::Whole => unreachable!("a whole extent is skipped"),
            Extent::At(v) => {
                let picked = pool.take()?;
                scalar_with(k, ops, param, loops, v, picked, pool, &MOVER_INDEX, plan, cbs)?;
                ops.push(Op::i_arith(IOp::Eq, mine, mine, picked));
                pool.give(picked);
            }
            Extent::Range(a, b) => {
                // `mine >= a`: the negation of `mine < a`.
                let bound = pool.take()?;
                scalar_with(k, ops, param, loops, a, bound, pool, &MOVER_INDEX, plan, cbs)?;
                let below = pool.take()?;
                ops.push(Op::i_arith(IOp::Slt, below, mine, bound));
                pool.give(bound);
                ops.push(Op::i_arith(IOp::Eq, below, below, reg::ZERO));
                // `mine < b`, and the two together.
                let bound = pool.take()?;
                scalar_with(k, ops, param, loops, b, bound, pool, &MOVER_INDEX, plan, cbs)?;
                let above = pool.take()?;
                ops.push(Op::i_arith(IOp::Slt, above, mine, bound));
                pool.give(bound);
                ops.push(Op::i_arith(IOp::And, below, below, above));
                pool.give(above);
                ops.push(Op::i_arith(IOp::Add, mine, below, reg::ZERO));
                pool.give(below);
            }
        }
        if let Some(acc) = cond {
            ops.push(Op::i_arith(IOp::And, acc, acc, mine));
            pool.give(mine);
        } else {
            cond = Some(mine);
        }
    }
    Ok(cond)
}

/// The byte offsets of an `expand` site's words.
///
/// The first four are the protocol ([`crate::kernel::McastSite`]); the rest is the
/// geometry, spilled because a mover has six registers and a span has more
/// terms than that. The fold is once per page — a 2 KiB multicast — so a dozen
/// L1 words cost nothing against it.
pub(super) const SITE_ARRIVE: u32 = crate::kernel::McastSite { base: 0 }.data();
pub(super) const SITE_CREDIT: u32 = crate::kernel::McastSite { base: 0 }.credit();
pub(super) const SITE_RET: u32 = crate::kernel::McastSite { base: 0 }.ret();
pub(super) const SITE_ONE: u32 = crate::kernel::McastSite { base: 0 }.one();
pub(super) const SITE_MY_X: u32 = 32;
pub(super) const SITE_MY_Y: u32 = 36;
pub(super) const SITE_LO_X: u32 = 40;
pub(super) const SITE_HI_X: u32 = 44;
pub(super) const SITE_LO_Y: u32 = 48;
pub(super) const SITE_HI_Y: u32 = 52;
pub(super) const SITE_LEAD_X: u32 = 56;
pub(super) const SITE_LEAD_Y: u32 = 60;
pub(super) const SITE_IS_LEADER: u32 = 64;
pub(super) const SITE_IS_RECEIVER: u32 = 68;
pub(super) const SITE_REMOTE: u32 = 72;
pub(super) const SITE_RECT: u32 = 76;
pub(super) const SITE_LEAD_WORD: u32 = 80;
pub(super) const SITE_NEAR: u32 = 84;
pub(super) const SITE_FAR: u32 = 88;
// The expand arrival protocol's counters, in the site block's spare words
// (20..31 and 92..95; geometry scratch is 32..91). Every word but GOT is a
// monotonic counter, so no trip runs ahead of the signal it waits for and no
// launch needs a reset: each wait names an absolute count.
//
// - PACKED counts the packer's fills of this site's page (T2 writes, the
//   leader's send waits). The send reads the very page the packer filled, on
//   another core, with no other circular-buffer operation between them.
// - GOT is the receiver-side arrival flag's wake-up for the unpacker: B sets
//   it after polling the arrival flag, T0 waits for it before unpacking the
//   page, then clears it. A flag (not a counter) because B's next write is
//   chained behind T0's clear through DONE.
// - DONE counts the unpacker's consumed arrivals (T0 writes after each
//   unpack, B waits before the next trip's deposit). The leader's send of trip
//   t+1 rides on deposits that ride on DONE(t), so a send never overwrites a
//   page T0 is still reading.
// - TRIP is B's own trip count for the site, the absolute bound both of
//   B's waits name.
pub(super) const SITE_PACKED: u32 = 20;
/// The leader body's step beacon, for the stall dump only (`SKAM_STAGES`): a
/// spare word between `ret` and `one` that no protocol touches.
pub(super) const SITE_STAGE: u32 = 12;
pub(super) const SITE_GOT: u32 = 24;
pub(super) const SITE_DONE: u32 = 28;
pub(super) const SITE_TRIP: u32 = 92;

pub(super) fn store_at(ops: &mut Vec<Op>, base: u8, at: u32, value: u8) {
    ops.push(Op::sw(value, base, at as i32));
}

pub(super) fn load_at(ops: &mut Vec<Op>, dest: u8, base: u8, at: u32) {
    ops.push(Op::lw(dest, base, at as i32));
}

/// The packed NoC coordinate of the logical `(x, y)` a site's scratch names,
/// read out of the staged table: `table[(y << 4) | x]`. The table is indexed by
/// shift rather than by multiply because its stride is the sixteen columns a
/// Blackhole can address.
pub(super) fn packed_corner(ops: &mut Vec<Op>, pool: &mut Pool, sbase: u8, x_at: u32, y_at: u32) -> Result<u8, ttStatus> {
    let coords = pool.take()?;
    ops.push(Op::load_arg(coords, crate::passes::mover::ARG_COORDS));
    let x = pool.take()?;
    let y = pool.take()?;
    let t = pool.take()?;
    load_at(ops, x, sbase, x_at);
    load_at(ops, y, sbase, y_at);
    ops.push(Op::Li { reg: t, value: 4 });
    ops.push(Op::i_arith(IOp::Sll, y, y, t));
    ops.push(Op::i_arith(IOp::Or, x, x, y));
    ops.push(Op::Li { reg: t, value: 2 });
    ops.push(Op::i_arith(IOp::Sll, x, x, t));
    ops.push(Op::i_arith(IOp::Add, x, x, coords));
    ops.push(Op::lw(t, x, 0));
    pool.give(y);
    pool.give(x);
    pool.give(coords);
    Ok(t)
}

/// `dest = sbase + at`, for a small constant.
pub(super) fn site_addr(ops: &mut Vec<Op>, dest: u8, sbase: u8, at: u32) -> Result<(), ttStatus> {
    let at = i32::try_from(at).map_err(|_| ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    ops.push(Op::addi(dest, sbase, at));
    Ok(())
}

/// Hook ownership for expand fills: the k-th expand of a cb is filled by
/// the k-th push of that same cb, in program order. The passes reorder the
/// triple (the K-split runs all 8 expands in one loop, all 8 fills in the
/// next), so "nearest preceding push" never matches; order index does. The
/// push hook increments PACKED for exactly its paired sites, and the load
/// arm keeps the arrival FIFO to itself — one arrival per expand, consumed
/// once by its load. Sharing one FIFO between the two hooks starved half
/// the sites ( KERNELS.md 286fee68: 8 arrivals against 16 required
/// consumptions, odd-site PACKED waits unsatisfiable on trip 1). A cb with
/// unequal expand/push counts pairs the first of each in order and leaves
/// the rest unclaimed (status quo for those shapes: an unpaired expand's
/// PACKED wait is only satisfiable when its leader path never runs with a
/// non-zero remote count, which depends on runtime coordinates, so no
/// compile-time refusal can name it — see ).
pub(super) fn pair_expand_pushes(k: &Kernel, cb_of: &BTreeMap<OpId, CbId>, site_of: &BTreeMap<OpId, usize>) -> BTreeMap<OpId, Vec<usize>> {
    let mut pushes: BTreeMap<CbId, Vec<OpId>> = BTreeMap::new();
    let mut expands: BTreeMap<CbId, Vec<(OpId, usize)>> = BTreeMap::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Push { cb, .. } => {
                if let Some(c) = cb_of.get(&cb) {
                    pushes.entry(*c).or_default().push(id);
                }
            }
            Op::Expand { src, .. } | Op::ExpandPull { src, .. } => {
                if let (Some(c), Some(site)) = (cb_of.get(&src), site_of.get(&id)) {
                    expands.entry(*c).or_default().push((id, *site));
                }
            }
            _ => {}
        }
    }
    let mut paired: BTreeMap<OpId, Vec<usize>> = BTreeMap::new();
    for (cb, sites) in &expands {
        if let Some(ps) = pushes.get(cb) {
            for ((_, site), push) in sites.iter().zip(ps.iter()) {
                paired.entry(*push).or_default().push(*site);
            }
        }
    }
    paired
}

/// The site block's base address into a fresh register: the launch's site
/// table plus this expand's offset. Every core's program is called with the
/// same argument array, so this works on any role's stream.
pub(super) fn site_base(ops: &mut Vec<Op>, pool: &mut Pool, site: usize) -> Result<u8, ttStatus> {
    let base = pool.take()?;
    ops.push(Op::load_arg(base, crate::passes::mover::ARG_MCAST_SITES));
    let off = pool.take()?;
    ops.push(Op::li(off, site as u32 * crate::kernel::McastSite::BYTES));
    ops.push(Op::i_arith(IOp::Add, base, base, off));
    pool.give(off);
    Ok(base)
}

/// The sender's post-send fence, exactly tt-metal's: `send_rectangle_`
/// dispatches payload then flag and `send` then calls `fence_`
/// (`mcast_pipe.inl:145-146,99`), whose default guard waits
/// `wait_write_sources_read` (`pipe_common.hpp:21-31`) -- on Blackhole
/// `async_writes_flushed<TXN_ID>({trid = 0})`, that is
/// `NIU_MST_WRITE_REQS_OUTGOING_ID(0) == 0`
/// (`ncrisc_noc_nonposted_write_with_transaction_id_sent`,
/// `noc_nonblocking_api.h:754`). It is a source-reuse barrier: the payload's
/// landing is ordered by the linked sequence and paced by the receivers'
/// credits, which is why no acknowledgement is counted here.
pub(super) fn mcast_drain(ops: &mut Vec<Op>, pool: &mut Pool, target: Target) -> Result<(), ttStatus> {
    match target {
        // The Quasar multicast polls its own write buffer to sent immediately
        // after the issue (`emit_mcast_request_quasar`), so the payload is out
        // of L1 before the flag is staged.
        Target::Quasar => Ok(()),
        Target::Blackhole => {
            let untagged = tt_isa::arch::blackhole::noc::niu::TxnId::new(0).expect("transaction id 0 exists");
            niu_wait_zero(ops, pool, reg::T5, tt_isa::arch::blackhole::noc::niu::write_reqs_outgoing(untagged) as i32)
        }
    }
}

/// Write a step number into the site's spare stage word, so a timed-out launch
/// can say which step of the expand each core reached. `SKAM_STAGES` only.
pub(super) fn stage_mark(ops: &mut Vec<Op>, pool: &mut Pool, sbase: u8, step: u32) -> Result<(), ttStatus> {
    if std::env::var_os("SKAM_STAGES").is_none() {
        return Ok(());
    }
    let word = pool.take()?;
    ops.push(Op::li(word, step));
    store_at(ops, sbase, SITE_STAGE, word);
    pool.give(word);
    Ok(())
}

/// `*addr += 1`, where `addr` is a site-block word address in a register: the
/// trip-counted signal one core raises and another waits for with
/// `L1PollBelow`. One writer per word, so the read-modify-write is exact.
pub(super) fn incr_word(ops: &mut Vec<Op>, pool: &mut Pool, addr: u8) -> Result<(), ttStatus> {
    let v = pool.take()?;
    ops.push(Op::lw(v, addr, 0));
    ops.push(Op::addi(v, v, 1));
    ops.push(Op::sw(v, addr, 0));
    pool.give(v);
    Ok(())
}

/// `1` when `lo <= v <= hi`, `0` otherwise, from the site's scratch.
///
/// Both bounds are checked: the upper as `hi - lo >= v - lo` and the lower as
/// `!(v < lo)`, each in signed arithmetic. Every coordinate is small and
/// non-negative, so the signed forms are exact. Checking only the upper bound
/// lets a core below `lo` count as inside: it then waits as a receiver for a
/// page whose rectangle never names it, and the launch never finishes.
pub(super) fn within(ops: &mut Vec<Op>, pool: &mut Pool, sbase: u8, v_at: u32, lo_at: u32, hi_at: u32) -> Result<u8, ttStatus> {
    let value = pool.take()?;
    let span = pool.take()?;
    let out = pool.take()?;
    load_at(ops, value, sbase, v_at);
    load_at(ops, out, sbase, lo_at);
    // The lower bound first, while `value` still holds `v`: `!(v < lo)`.
    // `Eq` against the zero register inverts without needing a constant in a
    // register of its own.
    let below = pool.take()?;
    ops.push(Op::i_arith(IOp::Slt, below, value, out));
    let lower = pool.take()?;
    ops.push(Op::i_arith(IOp::Eq, lower, below, reg::ZERO));
    pool.give(below);
    ops.push(Op::i_arith(IOp::Sub, value, value, out));
    load_at(ops, span, sbase, hi_at);
    load_at(ops, out, sbase, lo_at);
    ops.push(Op::i_arith(IOp::Sub, span, span, out));
    ops.push(Op::i_arith(IOp::Slt, out, span, value));
    let inside = pool.take()?;
    // `!(span < value)`: `Eq` against the zero register inverts without needing
    // a constant in a register of its own.
    ops.push(Op::i_arith(IOp::Eq, inside, out, reg::ZERO));
    // Both bounds: a core below `lo` or above `hi` is outside.
    ops.push(Op::i_arith(IOp::And, inside, inside, lower));
    pool.give(lower);
    pool.give(out);
    pool.give(span);
    pool.give(value);
    Ok(inside)
}

/// The first and last coordinate an extent names, into the site's scratch:
/// `Whole` is the launch grid's own extent, `At` is one coordinate, `Range` is
/// `a .. b - 1`.
pub(super) fn extent_bounds(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    base: u8,
    extent: Extent,
    lo_at: u32,
    hi_at: u32,
    whole_arg: i32,
) -> Result<(), ttStatus> {
    match extent {
        Extent::Whole => {
            let n = pool.take()?;
            ops.push(Op::load_arg(n, whole_arg));
            let one = pool.take()?;
            ops.push(Op::Li { reg: one, value: 1 });
            ops.push(Op::i_arith(IOp::Sub, n, n, one));
            pool.give(one);
            store_at(ops, base, hi_at, n);
            pool.give(n);
            store_at(ops, base, lo_at, reg::ZERO);
        }
        Extent::At(v) => {
            let r = pool.take()?;
            scalar_with(k, ops, param, loops, v, r, pool, &MOVER_INDEX, plan, cbs)?;
            store_at(ops, base, lo_at, r);
            store_at(ops, base, hi_at, r);
            pool.give(r);
        }
        Extent::Range(a, b) => {
            let r = pool.take()?;
            scalar_with(k, ops, param, loops, a, r, pool, &MOVER_INDEX, plan, cbs)?;
            store_at(ops, base, lo_at, r);
            scalar_with(k, ops, param, loops, b, r, pool, &MOVER_INDEX, plan, cbs)?;
            let one = pool.take()?;
            ops.push(Op::Li { reg: one, value: 1 });
            ops.push(Op::i_arith(IOp::Sub, r, r, one));
            pool.give(one);
            store_at(ops, base, hi_at, r);
            pool.give(r);
        }
    }
    Ok(())
}

/// `expand`: every leader publishes its page into the cores its part of the
/// span names, with one NoC multicast each.
///
/// The program is one text, so every core decides from its own coordinate:
///
/// - a **leader** agrees with `from` on the axes `from` pins, so there are
///   `|from|` of them, each owning the part of `span` that shares its
///   coordinate on the axes `from` leaves open;
/// - a **receiver** is in the span and is not a leader.
///
/// The protocol is the cheapest one that is correct, and every piece of it is
/// forced:
///
/// - *flow control* is a credit count in the leader's own L1, one per receiver.
///   A receiver deposits one when it has a page it can spare, so the leader runs
///   ahead by the cb's depth instead of stalling on each page. The counter is
///   only ever incremented, so it is never re-armed and no reset can race a
///   deposit.
/// - *completion* is the request's own transaction counter. A response-marked
///   multicast leaves it at `1 - recipients`; both requests share the id, so one
///   wait covers the page and the flag. Nothing is counted in software.
/// - *ordering* between the page and the arrival flag is the static multicast
///   virtual channel's: two requests from this NIU to this rectangle take the
///   same route in order, which is tt-metal's own construction
///   (`noc_async_write_multicast` then `noc_semaphore_set_multicast`). Waiting
///   for the page's acknowledgements before sending the flag would be stronger
///   and would cost a round trip per page for a guarantee the route already
///   gives.
///
/// The leader's own page is not a recipient (`BRCST_SRC_INCLUDE` clear): it
/// already holds what its read brought.
pub(super) fn expand_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut Kernel,
    site: usize,
    src: OpId,
    offset: OpId,
    pages: OpId,
    span: &Span,
    from: &Span,
    pending: &mut Vec<(CbId, usize, Vec<crate::kernel::OpId>)>,
    pull: bool,
    packer_fill: bool,
) -> Result<(), ttStatus> {
    use crate::passes::mover::{ARG_GRID_X, ARG_GRID_Y, ARG_MCAST_SITES};
    let target = m.target;
    let cb = *plan.cb.get(&src).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let (dtype, page) = match *k.at(src) {
        Op::CbId { dtype, page, .. } => (dtype, page),
        _ => {
            eprintln!("libskamandros: {}: expand of {src}: {:?} is not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(src));
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let page_bytes = crate::dtype::page_bytes(dtype, page);
    let len = page_bytes;
    if len == 0 || len > tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES {
        let _ = (len, page);
        eprintln!(
            "libskamandros: {}: expand of {src}: page {page:?} of {dtype:?} is {len} bytes, outside 1..={}",
            ttStatus::TT_ERROR_NOC_REQUEST_BYTES,
            tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES
        );
        return Err(ttStatus::TT_ERROR_NOC_REQUEST_BYTES);
    }

    let mut ops: Vec<Op> = Vec::new();
    let mut pool = Pool::new(&MOVER_POOL);

    // The site block. `sbase` stays live for the whole op; everything else is
    // reloaded from scratch when it is needed, because six registers is the
    // whole pool.
    let sbase = pool.take()?;
    ops.push(Op::load_arg(sbase, ARG_MCAST_SITES));
    {
        let off = pool.take()?;
        ops.push(Op::li(off, site as u32 * crate::kernel::McastSite::BYTES));
        ops.push(Op::i_arith(IOp::Add, sbase, sbase, off));
        pool.give(off);
    }

    // This core's coordinate, and the span's bounds.
    {
        let x = pool.take()?;
        ops.push(Op::LoadCoord { reg: x, axis: 0 });
        store_at(&mut ops, sbase, SITE_MY_X, x);
        pool.give(x);
        let y = pool.take()?;
        ops.push(Op::LoadCoord { reg: y, axis: 1 });
        store_at(&mut ops, sbase, SITE_MY_Y, y);
        pool.give(y);
    }
    extent_bounds(k, plan, param, loops, &m.cbs, &mut ops, &mut pool, sbase, span.x(), SITE_LO_X, SITE_HI_X, ARG_GRID_X)?;
    extent_bounds(k, plan, param, loops, &m.cbs, &mut ops, &mut pool, sbase, span.y(), SITE_LO_Y, SITE_HI_Y, ARG_GRID_Y)?;

    // inside := the span holds me on both axes.
    let inside = within(&mut ops, &mut pool, sbase, SITE_MY_X, SITE_LO_X, SITE_HI_X)?;
    {
        let other = within(&mut ops, &mut pool, sbase, SITE_MY_Y, SITE_LO_Y, SITE_HI_Y)?;
        ops.push(Op::i_arith(IOp::And, inside, inside, other));
        pool.give(other);
    }

    // leader := inside, and my coordinate agrees with the pick on every axis it
    // pins. The pick's coordinate on a pinned axis is also the leader a
    // receiver credits, so it is kept.
    let leader = pool.take()?;
    ops.push(Op::i_arith(IOp::Add, leader, inside, reg::ZERO));
    for (extent, my_at, lead_at) in [(from.x(), SITE_MY_X, SITE_LEAD_X), (from.y(), SITE_MY_Y, SITE_LEAD_Y)] {
        match extent {
            Extent::Whole => {
                let mine = pool.take()?;
                load_at(&mut ops, mine, sbase, my_at);
                store_at(&mut ops, sbase, lead_at, mine);
                pool.give(mine);
            }
            Extent::At(v) => {
                let picked = pool.take()?;
                scalar_with(k, &mut ops, param, loops, v, picked, &mut pool, &MOVER_INDEX, plan, &m.cbs)?;
                store_at(&mut ops, sbase, lead_at, picked);
                let mine = pool.take()?;
                load_at(&mut ops, mine, sbase, my_at);
                let same = pool.take()?;
                ops.push(Op::i_arith(IOp::Eq, same, mine, picked));
                ops.push(Op::i_arith(IOp::And, leader, leader, same));
                pool.give(same);
                pool.give(mine);
                pool.give(picked);
            }
            Extent::Range(..) => {
                return Err(crate::status::internal_bug("lower: an expand pick axis is a run"));
            }
        }
    }
    store_at(&mut ops, sbase, SITE_IS_LEADER, leader);
    // receiver := inside && !leader
    {
        let receiver = pool.take()?;
        ops.push(Op::i_arith(IOp::Eq, receiver, leader, reg::ZERO));
        ops.push(Op::i_arith(IOp::And, receiver, receiver, inside));
        store_at(&mut ops, sbase, SITE_IS_RECEIVER, receiver);
        pool.give(receiver);
    }
    // The leader's packed coordinate, from the coordinate table: a receiver's
    // credit atomic names it as the remote endpoint, and it depends only on the
    // site geometry, so it is staged with the rest of the geometry.
    {
        let word = packed_corner(&mut ops, &mut pool, sbase, SITE_LEAD_X, SITE_LEAD_Y)?;
        store_at(&mut ops, sbase, SITE_LEAD_WORD, word);
        pool.give(word);
    }
    pool.give(leader);
    pool.give(inside);

    // The leader's rectangle: the span bounds on an axis the pick pins to one
    // cell, and this core's own coordinate on an axis the pick leaves open
    // (`..` -- "the coordinate this receiver already has", so the slab is one
    // cell thick). remote is the rectangle's cells less this one, zero when
    // the swap needs no request.
    let (near_x, far_x) = if matches!(from.x(), Extent::Whole) {
        (SITE_MY_X, SITE_MY_X)
    } else {
        (SITE_LO_X, SITE_HI_X)
    };
    let (near_y, far_y) = if matches!(from.y(), Extent::Whole) {
        (SITE_MY_Y, SITE_MY_Y)
    } else {
        (SITE_LO_Y, SITE_HI_Y)
    };
    {
        let cells = pool.take()?;
        let other = pool.take()?;
        load_at(&mut ops, cells, sbase, far_x);
        load_at(&mut ops, other, sbase, near_x);
        ops.push(Op::i_arith(IOp::Sub, cells, cells, other));
        ops.push(Op::i_arith(IOp::Add, cells, cells, reg::ZERO));
        let one = pool.take()?;
        ops.push(Op::Li { reg: one, value: 1 });
        ops.push(Op::i_arith(IOp::Add, cells, cells, one));
        load_at(&mut ops, other, sbase, far_y);
        let height = pool.take()?;
        load_at(&mut ops, height, sbase, near_y);
        ops.push(Op::i_arith(IOp::Sub, other, other, height));
        ops.push(Op::i_arith(IOp::Add, other, other, one));
        ops.push(Op::i_arith(IOp::Mul, cells, cells, other));
        ops.push(Op::i_arith(IOp::Sub, cells, cells, one));
        store_at(&mut ops, sbase, SITE_REMOTE, cells);
        pool.give(one);
        pool.give(height);
        pool.give(other);
        pool.give(cells);
    }
    // The rectangle's word: the far corner in the low half and the near corner
    // in the high half, both in the NoC's own coordinates. The corners come
    // from the staged table, because a logical column is not a physical one on
    // a harvested chip.
    {
        let far = packed_corner(&mut ops, &mut pool, sbase, far_x, far_y)?;
        store_at(&mut ops, sbase, SITE_FAR, far);
        pool.give(far);
        let near = packed_corner(&mut ops, &mut pool, sbase, near_x, near_y)?;
        store_at(&mut ops, sbase, SITE_NEAR, near);
        pool.give(near);

        // rect = x_end | y_end << 6 | x_start << 12 | y_start << 18
        let rect = pool.take()?;
        let far = pool.take()?;
        let mask = pool.take()?;
        load_at(&mut ops, far, sbase, SITE_FAR);
        ops.push(Op::li(mask, 0x3F));
        ops.push(Op::i_arith(IOp::And, rect, far, mask));
        ops.push(Op::li(mask, 0xFC0));
        ops.push(Op::i_arith(IOp::And, far, far, mask));
        ops.push(Op::i_arith(IOp::Or, rect, rect, far));
        pool.give(far);
        let near = pool.take()?;
        load_at(&mut ops, near, sbase, SITE_NEAR);
        ops.push(Op::li(mask, 0x3F));
        ops.push(Op::i_arith(IOp::And, near, near, mask));
        ops.push(Op::li(mask, 12));
        ops.push(Op::i_arith(IOp::Sll, near, near, mask));
        ops.push(Op::i_arith(IOp::Or, rect, rect, near));
        load_at(&mut ops, near, sbase, SITE_NEAR);
        ops.push(Op::li(mask, 6));
        ops.push(Op::i_arith(IOp::Srl, near, near, mask));
        ops.push(Op::li(mask, 0x3F));
        ops.push(Op::i_arith(IOp::And, near, near, mask));
        // `y_start` sits 24 bits above `x_start`: six node-id bits each, and the
        // coordinate word is `x_end | y_end << 6 | x_start << 12 | y_start << 18`
        // (tt-metal's `NOC_MULTICAST_COORD`).
        ops.push(Op::li(mask, 18));
        ops.push(Op::i_arith(IOp::Sll, near, near, mask));
        ops.push(Op::i_arith(IOp::Or, rect, rect, near));
        store_at(&mut ops, sbase, SITE_RECT, rect);
        pool.give(mask);
        pool.give(near);
        pool.give(rect);
    }

    // --- the leader's body
    let cond = pool.take()?;
    load_at(&mut ops, cond, sbase, SITE_IS_LEADER);
    ops.push(Op::IfNonZero { cond });
    pool.give(cond);
    // The pages this block fans out are the leader's own reads, and they have
    // to be in L1 before the NIU reads them out: tt-metal waits here
    // (`reader_bmm_tile_layout_in0_sender_padding_metal2.cpp`: "Barrier! make
    // sure the reads are done", then `sender->send(...)`, line 407). The cb's circular-buffer operation
    // drains after the send ([`drain_niu`]), which is too late for a fan-out
    // that reads the same pages.
    stage_mark(&mut ops, &mut pool, sbase, 1)?;
    ops.push(niu_drain());
    stage_mark(&mut ops, &mut pool, sbase, 2)?;

    stage_mark(&mut ops, &mut pool, sbase, 3)?;
    {
        let remote = pool.take()?;
        load_at(&mut ops, remote, sbase, SITE_REMOTE);
        ops.push(Op::IfNonZero { cond: remote });
        pool.give(remote);
    }

    // One credit per receiver, taken as a batch: the counter only grows, so the
    // leader's subtraction leaves the difference for the next page.
    {
        let credit = pool.take()?;
        site_addr(&mut ops, credit, sbase, SITE_CREDIT)?;
        let remote = pool.take()?;
        load_at(&mut ops, remote, sbase, SITE_REMOTE);
        let value = pool.take()?;
        ops.push(Op::l1_poll_below(credit, value, remote));
        ops.push(Op::i_arith(IOp::Sub, value, value, remote));
        pool.give(remote);
        ops.push(Op::sw(value, credit, 0));
        stage_mark(&mut ops, &mut pool, sbase, 4)?;
        pool.give(value);
        pool.give(credit);
    }

    // The packer's fill signal: T2 counts every fill of this page into
    // the site's PACKED word, and this send waits for the trip's count,
    // so the multicast reads the page the packer wrote, not the trip
    // before's. TRIP is this tile's own trip count for the site.
    //
    // Only a packer fill needs this wait. A reader fill is produced by this
    // same core in program order before the expand, and the `niu_drain`
    // above has already ordered it against the NIU; worse, the reader's
    // single block push is emitted *after* a multi-page expand (so a
    // receiver publishes only pages that arrived), which would make the
    // leader's wait name its own future count and deadlock the tile.
    if packer_fill {
        let trip = pool.take()?;
        load_at(&mut ops, trip, sbase, SITE_TRIP);
        let bound = pool.take()?;
        let one = pool.take()?;
        ops.push(Op::Li { reg: one, value: 1 });
        ops.push(Op::i_arith(IOp::Add, bound, trip, one));
        pool.give(one);
        pool.give(trip);
        let packed = pool.take()?;
        site_addr(&mut ops, packed, sbase, SITE_PACKED)?;
        let cur = pool.take()?;
        ops.push(Op::l1_poll_below(packed, cur, bound));
        pool.give(cur);
        pool.give(packed);
        pool.give(bound);
    }

    // The block: the cb's page `offset`, `pages` of them, and every receiver's
    // landing page is the same index — the program is uniform, so both sides
    // name it the same way. A block reserves its pages in one go, so they are
    // contiguous from that page, and the program says how many by `pages`
    // (tt-metal's `in0_block_size_bytes`, one `send` for the whole block).
    let count = k.const_i32(pages).and_then(|n| u32::try_from(n).ok()).filter(|n| *n > 0).ok_or(ttStatus::TT_TODO_COLLECTIVE)?;
    // The NIU takes at most [`MAX_REQUEST_BYTES`] per request, so a block is
    // split at whole pages: tt-metal's `async_write_multicast` splits its
    // `size_bytes` the same way (`noc_async_write_multicast_impl`), and the
    // receiver's landing address stays contiguous either way.
    let per = (tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES / page_bytes).max(1);
    let chunks = count.div_ceil(per);
    // A pull moves no page on the leader: the leader fills its pages and
    // multicasts only the arrival flag below, and the receivers read the
    // pages out of this core's L1 themselves. Everything else on this
    // branch — the credit wait above, the flag, the trip count — is
    // unchanged, so the leader still cannot overwrite a page a receiver
    // has not consumed.
    if !pull {
        let page_addr = expand_block_addr(k, plan, param, loops, &mut ops, &mut pool, cb, offset, page_bytes, &m.cbs)?;
        for chunk in 0..chunks {
            if chunk > 0 {
                let step = per.checked_mul(page_bytes).ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
                // `Li` into a scratch and add: the mover pool is six registers, and
                // the address is the only long-lived one here.
                let at_reg = pool.take()?;
                ops.push(Op::li(at_reg, step));
                ops.push(Op::i_arith(IOp::Add, page_addr, page_addr, at_reg));
                pool.give(at_reg);
            }
            let len = (count - chunk * per).min(per) * page_bytes;
            emit_mcast_request(&mut ops, &mut pool, target, sbase, page_addr, page_addr, len, true)?;
        }
        pool.give(page_addr);
        stage_mark(&mut ops, &mut pool, sbase, 5)?;
    }
    // Blackhole flush between payload and flag (tt-metal's classic reader:
    // `noc_async_writes_flushed()` after the data multicast, before
    // `noc_semaphore_set_multicast` — "the commands go into separate cmd
    // buffer FIFOs and may not be sent in order they are issued",
    // `reader_bmm_tile_layout_in0_sender_in1_receiver.cpp`). The linked
    // terminator below is the ttnn `mcast_pipe` ordering; both now hold.
    // `SKAM_NO_MCAST_FENCE` is the test-only control that drops the flush.
    if std::env::var_os("SKAM_NO_MCAST_FENCE").is_none() {
        mcast_drain(&mut ops, &mut pool, target)?;
    }
    stage_mark(&mut ops, &mut pool, sbase, 6)?;
    // The arrival flag: four bytes from this site's `one` to the same word in
    // every receiver.
    {
        let one = pool.take()?;
        site_addr(&mut ops, one, sbase, SITE_ONE)?;
        let arrive = pool.take()?;
        site_addr(&mut ops, arrive, sbase, SITE_ARRIVE)?;
        emit_mcast_request(&mut ops, &mut pool, target, sbase, one, arrive, 4, false)?;
        pool.give(arrive);
        pool.give(one);
    }
    stage_mark(&mut ops, &mut pool, sbase, 7)?;
    // The requests' completion is the receivers' credits, not an
    // acknowledgement: a credit can only be deposited after the page was
    // consumed, which is after the NIU drained it out of this core's L1. So
    // nothing waits on this transaction id's counter, and nothing reads it —
    // which is also why it is a second id, so its drift cannot disturb the
    // copies' wait for their own.
    ops.push(Op::EndIf);
    // The unpacker's wake-up is one boolean word per site, so this path must
    // not raise it for a second trip before T0 has consumed the first: the
    // second `store 1` would be the same word as the first, and T0's `store 0`
    // would then destroy the newer wake-up while the reader ran ahead, leaving
    // T0 waiting for a trip nobody will announce again. Measured on a
    // one-column grid, where the A expand pins x and so has no remote
    // receivers to pace the leader: every worker stopped at `done 9 / trip 10`.
    // This trip's send ran (or was correctly skipped for a one-cell span):
    // count it, the bound the next trip's waits name. Outside the remote
    // check so the count advances even when there is nobody to send to.
    // The unpacker's wake-up goes out on every path — the unpack role has
    // no branch, so T0 waits for this word unconditionally.
    {
        let got = pool.take()?;
        site_addr(&mut ops, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
        let trip_at = pool.take()?;
        site_addr(&mut ops, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
    }
    ops.push(Op::EndIf);

    // --- the receiver's body: give the leader its credit, then wait — with the
    // L0 cache invalidated — for the flag the leader's second multicast writes.
    let cond = pool.take()?;
    load_at(&mut ops, cond, sbase, SITE_IS_RECEIVER);
    ops.push(Op::IfNonZero { cond });
    pool.give(cond);
    // The unpacker's consume signal: T0 counts every unpacked arrival into
    // DONE, and this trip's deposit waits for the previous trip's count, so
    // the leader's next send never overwrites a page T0 is still reading.
    {
        // `SKAM_LAG` is how many blocks the credit lets the leader run ahead
        // (the operand ring's depth minus one; `SKAM_DEPTH` sets the ring).
        let lag: u32 = std::env::var("SKAM_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        // tt-metal's credit is a *space* credit, one block ahead of the
        // consumer: `dfb_in1.reserve_back` succeeds when the ring's slot for
        // this block is free, which with `MCAST_INPUT_BUFFERING_DEPTH = 2` is
        // after the compute popped block i-2, not i-1
        // (`reader_bmm_tile_layout_in1_receiver_writer_padding.cpp:119-130`).
        // The bound is therefore DONE >= TRIP - 1 (nothing to wait for on the
        // first trip), and the counted wake-up above is what makes it safe:
        // trip i lands in slot i&1 while T0 still unpacks trip i-1.
        let trip = pool.take()?;
        load_at(&mut ops, trip, sbase, SITE_TRIP);
        ops.push(Op::IfNonZero { cond: trip });
        let bound = pool.take()?;
        let one = pool.take()?;
        ops.push(Op::li(one, lag));
        ops.push(Op::i_arith(IOp::Sub, bound, trip, one));
        // `trip - lag` underflows for the first `lag` trips; clamp to 0.
        let lt = pool.take()?;
        ops.push(Op::i_arith(IOp::Slt, lt, trip, one));
        ops.push(Op::IfNonZero { cond: lt });
        ops.push(Op::li(bound, 0));
        ops.push(Op::EndIf);
        pool.give(lt);
        pool.give(one);
        let done = pool.take()?;
        site_addr(&mut ops, done, sbase, SITE_DONE)?;
        let cur = pool.take()?;
        ops.push(Op::l1_poll_below(done, cur, bound));
        pool.give(cur);
        pool.give(done);
        pool.give(bound);
        ops.push(Op::EndIf);
        pool.give(trip);
    }
    // The leader's endpoint, held live past the credit deposit: a pull
    // reads the page through it after the arrival flag lands.
    let lead = pool.take()?;
    load_at(&mut ops, lead, sbase, SITE_LEAD_WORD);
    {
        // The credit word lives in the leader's tile.
        let credit = pool.take()?;
        site_addr(&mut ops, credit, sbase, SITE_CREDIT)?;
        let ret = pool.take()?;
        site_addr(&mut ops, ret, sbase, SITE_RET)?;
        emit_atomic_increment(&mut ops, &mut pool, target, credit, lead, ret, (SITE_CREDIT >> 2) & 3)?;
        // `lead` stays live: a pull reads the page through it below.
        pool.give(ret);
        pool.give(credit);
    }
    {
        let arrive = pool.take()?;
        site_addr(&mut ops, arrive, sbase, SITE_ARRIVE)?;
        let word = pool.take()?;
        ops.push(Op::l1_poll_non_zero(arrive, word));
        ops.push(Op::sw(reg::ZERO, arrive, 0));
        pool.give(word);
        pool.give(arrive);
    }
    // A pull reads the page out of the leader's L1 itself: the arrival
    // flag above is the only multicast. The leader's page address is this
    // core's own cb write pointer — the program is uniform, so the
    // leader's fills land at the same address this core writes to — and
    // the leader's endpoint is already in `lead`. One read barrier for
    // the block, before the unpacker consumes it.
    if pull {
        let page_addr = expand_block_addr(k, plan, param, loops, &mut ops, &mut pool, cb, offset, page_bytes, &m.cbs)?;
        for chunk in 0..chunks {
            if chunk > 0 {
                let step = per.checked_mul(page_bytes).ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
                let at_reg = pool.take()?;
                ops.push(Op::li(at_reg, step));
                ops.push(Op::i_arith(IOp::Add, page_addr, page_addr, at_reg));
                pool.give(at_reg);
            }
            let len = (count - chunk * per).min(per) * page_bytes;
            emit_pull_request(&mut ops, &mut pool, page_addr, lead, page_addr, len)?;
        }
        pool.give(page_addr);
        ops.push(niu_drain());
    }
    pool.give(lead);
    // The unpacker's wake-up: the arrival flag polled above is B's, but the
    // page is consumed by T0, on another core with no edge between them. T0
    // waits for this word before unpacking the page.
    {
        let got = pool.take()?;
        site_addr(&mut ops, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
    }
    // This trip's receive ran: count it, the bound the next trip's waits name.
    {
        let trip_at = pool.take()?;
        site_addr(&mut ops, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
    }
    ops.push(Op::EndIf);

    // Neither leader nor receiver: outside this expand's span. The unpack
    // role waits unconditionally, so this path still wakes it and still
    // counts its trip; without it an outside tile would hang T0 on a word
    // nobody writes. Live programs keep every tile inside every span they
    // run, so this body is insurance, not the common case.
    {
        let leader = pool.take()?;
        load_at(&mut ops, leader, sbase, SITE_IS_LEADER);
        let receiver = pool.take()?;
        load_at(&mut ops, receiver, sbase, SITE_IS_RECEIVER);
        let either = pool.take()?;
        ops.push(Op::i_arith(IOp::Or, either, leader, receiver));
        pool.give(leader);
        pool.give(receiver);
        let outside = pool.take()?;
        ops.push(Op::i_arith(IOp::Eq, outside, either, reg::ZERO));
        pool.give(either);
        ops.push(Op::IfNonZero { cond: outside });
        pool.give(outside);
        let got = pool.take()?;
        site_addr(&mut ops, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
        let trip_at = pool.take()?;
        site_addr(&mut ops, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
        ops.push(Op::EndIf);
    }

    // The arrival's trip rate is the expand's own loop nest: the consumer
    // may wait deeper (a resident block read across an inner loop) or not,
    // but the DONE count must run once per expand, so the owed entry — and
    // the Pop that releases it — are paced by this nest.
    pending.push((cb, site, loops.to_vec()));

    pool.give(sbase);
    for op in ops {
        m.push(Core::Reader, op);
    }
    Ok(())
}

/// tt-metal's four NIU command buffers (`noc_nonblocking_api.h:61-64`):
/// `BRISC_WR_CMD_BUF` 0 for large writes, `RD` 1 for all reads, `WR_REG` 2 for
/// small writes (registers, semaphores), `AT` 3 for atomics. A buffer starts
/// one `initiator::STRIDE` past the one before it, so its registers are at
/// `t5 + buffer * STRIDE + register`. tt-metal materializes that whole address
/// (`noc_nonblocking_api.h:176`: `(buf << NOC_CMD_BUF_OFFSET_BIT) + addr`);
/// here the program's NIU base in `t5` is biased instead, because a copy's
/// mover pool has no register to spare and `addi` needs none.
pub(super) const CMD_BUF_READ: u32 = 1;
pub(super) const CMD_BUF_AT: u32 = 3;

/// A command buffer's offset from the NIU base.
pub(super) fn cmd_buf_bias(buffer: u32) -> i32 {
    (buffer * tt_isa::arch::blackhole::noc::niu::initiator::STRIDE as u32) as i32
}

/// `reg += delta` with the hardware's 12-bit `addi`, in as many instructions as
/// the constant needs (a bias of `0x800` is two `addi 1024`). The split is why
/// a command buffer costs no register: the alternative, an `li` of the offset
/// and an `add`, would hold one across the whole request and a narrow copy has
/// none to give.
pub(super) fn add_imm(ops: &mut Vec<Op>, reg: u8, delta: i32) {
    let step = if delta < 0 { -1024 } else { 1024 };
    let mut left = delta;
    while left != 0 {
        let now = if left.abs() > 1024 { step } else { left };
        ops.push(Op::addi(reg, reg, now));
        left -= now;
    }
}

/// Spin until the word at `at(base)` reads zero: `lw`, then `bne` back to it.
/// These are the hardware's own two instructions, so the same spin serves a
/// request's `CMD_CTRL` on any command buffer and a status counter on `t5`.
/// The `lw` of `CMD_CTRL` first is the ordering `Counters.md:42-43` asks for
/// between an issue and the counters it feeds; `SKAM_NO_FENCE` is the
/// test-only control that omits it.
pub(super) fn niu_wait_zero(ops: &mut Vec<Op>, pool: &mut Pool, base: u8, at: i32) -> Result<(), ttStatus> {
    let word = pool.take()?;
    if std::env::var_os("SKAM_NO_FENCE").is_none() {
        ops.push(Op::lw(word, base, tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32));
    }
    ops.push(Op::lw(word, base, at));
    ops.push(Op::bne(word, reg::ZERO, -4));
    pool.give(word);
    Ok(())
}

/// One multicast write: the initiator's registers, then `CMD_CTRL`. It waits for
/// the NIU to accept the request, not for its acknowledgements, so the second
/// request of an `expand` can follow immediately.
///
/// The control word and the rectangle are read from the site's scratch, which
/// keeps them off the mover's six registers. The word itself is tt-metal's
/// `ncrisc_noc_fast_write` with `mcast` set (`noc_nonblocking_api.h:635-636`):
/// `BRCST_PACKET`, `PATH_RESERVE`, `RESP_MARKED`, `VC_LINKED` on the payload,
/// and the multicast class on the static virtual channel
/// (`NOC_MULTICAST_WRITE_VC` = 4, `dataflow_api_common.h:58`).
///
/// `linked` is the ordering between the page and the arrival flag, and it is
/// tt-metal's own: a readiness `Flag` makes the payload a **linked** write
/// sequence (`mcast_pipe.inl`: `linked = DATA_READY_SIGNAL == Flag`, passed to
/// `async_write_multicast`), and the flag is the **unlinked** write that
/// terminates it (`signal_ready_`: `set_multicast(..., linked=false)`). Without
/// the bit the two requests are merely on the same static channel, and a
/// receiver's flag poll can overtake the last rows of the page: measured as
/// zero rows in the block's page on the card, one 32-element row per page in a
/// few receivers, whenever the page's trip was the first one inside a loop.
pub(super) fn emit_mcast_request(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    target: Target,
    sbase: u8,
    src: u8,
    dest: u8,
    len: u32,
    linked: bool,
) -> Result<(), ttStatus> {
    match target {
        Target::Quasar => return emit_mcast_request_quasar(ops, pool, sbase, src, dest, len, linked),
        Target::Blackhole => {}
    }
    use tt_isa::arch::blackhole::noc::niu::initiator;
    // `CMD_WR | RESP_MARKED | BRCST_PACKET | VC_STATIC | PATH_RESERVE |
    // STATIC_VC(4)`: tt-metal's multicast fast write (`noc_nonblocking_api.h`,
    // `ncrisc_noc_fast_write` with `mcast` set), with `NOC_MULTICAST_WRITE_VC`
    // = 4 as the static channel (`dataflow_api_common.h:58`).
    //
    // `BRCST_XY` is left at zero — an x-major tree — for every rectangle.
    // tt-metal sets it from the caller's `multicast_mode`
    // (`firmware/src/tt-1xx/blackhole/noc.c:241`), but it picks the tree's
    // shape and not its recipients, and ttsim refuses the bit outright
    // (`noc_cmd_ctrl: noc_ctrl=0x181b2`). The shape is a routing choice to
    // revisit when the simulator models it.
    // Test-only, like `SKAM_NO_FENCE`: dropping the link is the control that
    // tells a linked-chain stall from every other wait in the send.
    let linked = linked && std::env::var_os("SKAM_NO_LINKED").is_none();
    let ctrl: u32 = 2 | (1 << 4) | (1 << 5) | if linked { 1 << 6 } else { 0 } | (1 << 7) | (1 << 8) | (1 << 15);
    let rect = pool.take()?;
    load_at(ops, rect, sbase, SITE_RECT);
    for (at, value) in [
        (initiator::TARG_ADDR_LO, src),
        (initiator::TARG_ADDR_MID, reg::ZERO),
        (initiator::TARG_ADDR_HI, reg::T3),
        (initiator::RET_ADDR_LO, dest),
        (initiator::RET_ADDR_MID, reg::ZERO),
        (initiator::RET_ADDR_HI, rect),
    ] {
        ops.push(Op::sw(value, reg::T5, at as i32));
    }
    // Untagged, as tt-metal's multicast is: `noc.h`'s `async_write_multicast`
    // static_asserts "Mcasts with transaction id are not supported yet", and
    // its source-reuse fence waits the untagged writes' outgoing queue. The
    // field is written explicitly so a copy's tag on this initiator cannot be
    // inherited.
    let word = pool.take()?;
    ops.push(Op::li(word, 0));
    ops.push(Op::sw(word, reg::T5, initiator::PACKET_TAG as i32));
    // `NOC_BRCST_EXCLUDE` = 0 before every multicast (`noc.c:238-241`): the
    // register persists across launches, and a nonzero mask prunes receivers
    // from the tree. We never write it elsewhere, so zero it here, every time.
    ops.push(Op::sw(reg::ZERO, reg::T5, initiator::BRCST_EXCLUDE as i32));
    for (value, at) in [
        (ctrl, initiator::CTRL),
        (len, initiator::AT_LEN_BE),
        (0, initiator::AT_DATA),
        (1, initiator::CMD_CTRL),
    ] {
        ops.push(Op::Li { reg: word, value });
        ops.push(Op::sw(word, reg::T5, at as i32));
    }
    // Accepted, not completed: the initiator is free for the next request.
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    pool.give(word);
    pool.give(rect);
    Ok(())
}

/// Quasar's multicast write: `ncrisc_noc_fast_write` with `mcast` set
/// (`tt_metal/hw/inc/internal/tt-2xx/quasar/noc_nonblocking_api_v2.h:63-115`),
/// called by `noc_async_write_multicast_impl` (`dataflow_api_raw.h:212-238`)
/// with `NOC_MULTICAST_WRITE_VC = 8` (`dataflow_api_common.h:51`).
///
/// The multicast rectangle is Quasar's own `NOC_MULTICAST_COORD`:
/// `x_end | y_end << 6 | x_start << 12 | y_start << 18`
/// (`noc/noc_parameters.h:457-459`), the same word this lowering builds in
/// `SITE_RECT`. The number of destination acks the NIU tracks is
/// `MCAST_DESTS` = the rectangle less the sender (`SITE_REMOTE`).
pub(super) fn emit_mcast_request_quasar(ops: &mut Vec<Op>, pool: &mut Pool, sbase: u8, src: u8, dest: u8, len: u32, linked: bool) -> Result<(), ttStatus> {
    use crate::passes::mover::ARG_TILE;
    use crate::quasar_mover::{MCAST_REQ_VC, MCAST_RESP_VC, MISC_LINKED, MISC_MULTICAST, MISC_WRITE_TRANS, WRITE_BUFFER, register};
    // Test-only control, same meaning as the Blackhole arm.
    let linked = linked && std::env::var_os("SKAM_NO_LINKED").is_none();
    let scratch = pool.take()?;
    let rect = pool.take()?;
    load_at(ops, rect, sbase, SITE_RECT);
    let dests = pool.take()?;
    load_at(ops, dests, sbase, SITE_REMOTE);
    // This tile's packed coordinate: a multicast names it as the source.
    ops.push(Op::LoadArg { reg: reg::T3, arg: (ARG_TILE * 4) as i32 });
    let staged = |ops: &mut Vec<Op>, register: u8, value: u32| {
        ops.push(Op::li(scratch, value));
        ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register, scratch));
    };
    staged(ops, register::MISC, MISC_WRITE_TRANS | MISC_MULTICAST | if linked { MISC_LINKED } else { 0 });
    staged(ops, register::REQ_VC, MCAST_REQ_VC);
    staged(ops, register::RESP_VC, MCAST_RESP_VC);
    // SRC_ADDR / SRC_COORD / DEST_ADDR / DEST_COORD: the same tile-local page
    // on both ends, the sender's coordinate and the rectangle.
    ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register::SRC_ADDR, src));
    ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register::SRC_COORD, reg::T3));
    ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register::DEST_ADDR, dest));
    ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register::DEST_COORD, rect));
    staged(ops, register::LEN_BYTES, len);
    ops.push(Op::cmdbuf_wr_reg(WRITE_BUFFER, register::MCAST_DESTS, dests));
    ops.push(Op::CmdbufIssue { buffer: WRITE_BUFFER });
    // `scmdbuf_wr_sent`: the write has left L1 (tt-metal's
    // `ncrisc_noc_nonposted_writes_sent`, `noc_cmd_buf_common.h:501-503`), the
    // ordering the Blackhole arm's accepted-stores wait gives.
    ops.push(Op::RoccPoll { write: true, reg: scratch });
    pool.give(dests);
    pool.give(rect);
    pool.give(scratch);
    Ok(())
}

/// One unicast read of a leader's L1 page: the pull half of an
/// `expand_pull`. The same initiator sequence as [`emit_request`]'s read,
/// but the target is a caller-supplied (address, endpoint) pair — the
/// leader's page at the leader's coordinates — instead of a decoded DRAM
/// address. The read answers on this tile's read path under `TXN` and is
/// counted in `S5` like every copy's read, so the block's single
/// [`niu_drain`] after the chunk loop covers the pull exactly as a copy's
/// circular-buffer operation covers a block.
pub(super) fn emit_pull_request(ops: &mut Vec<Op>, pool: &mut Pool, targ: u8, targ_hi: u8, ret: u8, len: u32) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::noc::niu::{CMD_RD, RESP_MARKED, STATIC_VC_1, initiator};
    let bias = cmd_buf_bias(CMD_BUF_READ);
    add_imm(ops, reg::T5, bias);
    if len == 0 || len > tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES {
        eprintln!(
            "libskamandros: {}: pull read of {len} bytes is outside 1..={}",
            ttStatus::TT_ERROR_NOC_REQUEST_BYTES,
            tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES
        );
        return Err(ttStatus::TT_ERROR_NOC_REQUEST_BYTES);
    }
    for (at, value) in [
        (initiator::TARG_ADDR_LO, targ),
        (initiator::TARG_ADDR_MID, reg::ZERO),
        (initiator::TARG_ADDR_HI, targ_hi),
        (initiator::RET_ADDR_LO, ret),
        (initiator::RET_ADDR_MID, reg::ZERO),
        (initiator::RET_ADDR_HI, reg::T3),
    ] {
        ops.push(Op::sw(value, reg::T5, at as i32));
    }
    ops.push(Op::Increment { reg: reg::S5 });
    let word = pool.take()?;
    for (value, at) in [
        ((crate::passes::mover::TXN.index() as u32) << 10, initiator::PACKET_TAG),
        (CMD_RD | RESP_MARKED | STATIC_VC_1, initiator::CTRL),
        (len, initiator::AT_LEN_BE),
    ] {
        ops.push(Op::Li { reg: word, value });
        ops.push(Op::sw(word, reg::T5, at as i32));
    }
    ops.push(Op::sw(reg::ZERO, reg::T5, initiator::AT_DATA as i32));
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    ops.push(Op::li(word, 1));
    ops.push(Op::sw(word, reg::T5, initiator::CMD_CTRL as i32));
    pool.give(word);
    add_imm(ops, reg::T5, -bias);
    Ok(())
}

/// One atomic increment of a remote L1 word: a receiver's credit to its leader.
/// This is tt-isa's `Command::AtomicIncrement` laid out by hand, as
/// [`emit_request`] lays out a copy: `NOC_AT_LEN_BE`'s increment opcode, a
/// full-width (`IntWidth` 31) add, and the word's place in its 16-byte unit.
///
/// The credit is not waited for here. tt-metal's receiver issues it and goes
/// straight on to wait for its readiness flag (`mcast_pipe.inl`, `receive`:
/// `consumer_ready_.up(...)` then `data_ready_.wait(...)`), draining the
/// atomics once at the kernel's end; the sender's wait for credits is what
/// orders the credit against the page. Waiting on the ID's outstanding counter
/// here was also wrong on its own terms: that counter is write completion, not
/// an atomic's response, and it never returns to zero once it is stale.
pub(super) fn emit_atomic_increment(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    target: Target,
    target_addr: u8,
    target_hi: u8,
    ret: u8,
    ofs: u32,
) -> Result<(), ttStatus> {
    match target {
        Target::Quasar => {
            // `noc_fast_atomic_increment` (`noc_nonblocking_api_v2.h:335-378`),
            // called by `noc_semaphore_inc` (`dataflow_api.h:2449-2458`) with
            // `vc = NOC_UNICAST_WRITE_VC` (1), `wrap = 31`, `posted = false`,
            // `program_ret_addr = false`. The atomic uses the simple command
            // buffer (`OVERLAY_AT_CMD_BUF = 2`), whose `INLINE_DATA` register
            // carries the increment.
            use crate::quasar_mover::{MISC_ATOMIC, RESP_VC_WRITE, SIMPLE_BUFFER, register};
            let word = pool.take()?;
            // `NOC_AT_INS(INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32(ofs)`:
            // the atomic opcode, its wrap and the word's place in the 16-byte unit
            // (`noc_parameters.h:191-205`, identical on Quasar).
            let at_len = (1u32 << 12) | (31 << 2) | (ofs & 3);
            for (reg, value) in [
                (register::MISC, MISC_ATOMIC),
                (register::REQ_VC, 1),
                (register::RESP_VC, RESP_VC_WRITE),
                (register::LEN_BYTES, at_len),
                (register::INLINE_DATA, 1),
            ] {
                ops.push(Op::li(word, value));
                ops.push(Op::cmdbuf_wr_reg(SIMPLE_BUFFER, reg, word));
            }
            ops.push(Op::cmdbuf_wr_reg(SIMPLE_BUFFER, register::DEST_ADDR, target_addr));
            ops.push(Op::cmdbuf_wr_reg(SIMPLE_BUFFER, register::DEST_COORD, target_hi));
            ops.push(Op::CmdbufIssue { buffer: SIMPLE_BUFFER });
            pool.give(word);
            let _ = ret;
            return Ok(());
        }
        Target::Blackhole => {}
    }
    use tt_isa::arch::blackhole::noc::niu::{RESP_MARKED, STATIC_VC_1, initiator};
    let bias = cmd_buf_bias(CMD_BUF_AT);
    add_imm(ops, reg::T5, bias);
    const CMD_AT: u32 = 1;
    const AT_INCREMENT: u32 = 1 << 12;
    let word = pool.take()?;
    for (at, value) in [
        (initiator::TARG_ADDR_LO, target_addr),
        (initiator::TARG_ADDR_MID, reg::ZERO),
        (initiator::TARG_ADDR_HI, target_hi),
        (initiator::RET_ADDR_LO, ret),
        (initiator::RET_ADDR_MID, reg::ZERO),
        (initiator::RET_ADDR_HI, reg::T3),
    ] {
        ops.push(Op::sw(value, reg::T5, at as i32));
    }
    let len_be = AT_INCREMENT | (31 << 2) | ofs;
    for (value, at) in [
        ((crate::passes::mover::TXN.index() as u32) << 10, initiator::PACKET_TAG),
        (CMD_AT | RESP_MARKED | STATIC_VC_1, initiator::CTRL),
        (len_be, initiator::AT_LEN_BE),
        (1, initiator::AT_DATA),
        (1, initiator::CMD_CTRL),
    ] {
        ops.push(Op::Li { reg: word, value });
        ops.push(Op::sw(word, reg::T5, at as i32));
    }
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    ops.push(Op::lw(word, reg::T5, initiator::CMD_CTRL as i32));
    pool.give(word);
    add_imm(ops, reg::T5, -bias);
    Ok(())
}

/// The per-copy read plan: the loop-invariant words of every request to one
/// parameter, resolved once before the copy's requests instead of re-decoded
/// per request (metalium's `dm::ReadPlan`, perf-log W2: the general path's
/// decode and checks were a third of a gathered tile's cost).
///
/// `page` is the argument block's page size and `units` is
/// `page_bytes / unit_bytes`, both as registers. They live in `s10`/`s11`,
/// which no other emitter names (no `S10`/`S11` in `src/`), so they survive
/// the whole copy without pool pressure; each copy sets them up before its
/// first request, so consecutive copies do not share them. The channel count
/// (`banks`) stays a per-request load: it is one `Lw`, while the hoisted
/// `units` division is the expensive one.
pub(super) struct RequestPlan {
    page: u8,
    units: u8,
}

/// libdivide's u32 divider generation (`libdivide_internal_u32_gen`,
/// non-branchfree), transcribed: `(magic, more)` where the quotient is
/// `mulhu(n, magic) >> (more & 0x1f)`, with the add step
/// `t = ((n - q) >> 1) + q` first when `more & 0x40`; `magic == 0` is a
/// power-of-two divisor and the quotient is `n >> more`. Verified against
/// the host division over edge and random dividends for every divisor to
/// 5000 plus large samples when this was written; the algorithm is
/// libdivide's proof, not a search.
pub(super) fn magic_u32(d: u32) -> (u32, u8) {
    debug_assert!(d > 0);
    let floor_log2 = 31 - d.leading_zeros();
    if d & (d - 1) == 0 {
        return (0, floor_log2 as u8);
    }
    let n = 1u128 << (32 + floor_log2);
    let q = (n / u128::from(d)) as u32;
    let rem = (n % u128::from(d)) as u32;
    let e = d - rem;
    if e < (1 << floor_log2) {
        (1u32.wrapping_add(q), floor_log2 as u8)
    } else {
        let mut q2 = q.wrapping_mul(2);
        let twice_rem = rem.wrapping_mul(2);
        if twice_rem >= d || twice_rem < rem {
            q2 = q2.wrapping_add(1);
        }
        (1u32.wrapping_add(q2), (floor_log2 as u8) | 0x40)
    }
}

/// `d = a / divisor`, unsigned, `divisor` a compile-time constant: the
/// libdivide multiply-high sequence (`mulhu` + shift, plus the add step for
/// the `more` form) in place of the divide instruction, as tt-metal's
/// `udivsi3_const_divisor` compiles (`mod_div_lib.h`). Both operands are
/// non-negative at every call site (page sizes and indices), so the unsigned
/// form computes the same quotient the signed `Div` did.
pub(super) fn emit_udiv_const(ops: &mut Vec<Op>, pool: &mut Pool, d: u8, a: u8, divisor: u32) -> Result<(), ttStatus> {
    let (magic, more) = magic_u32(divisor);
    if magic == 0 {
        let s = pool.take()?;
        ops.push(Op::li(s, u32::from(more)));
        ops.push(Op::i_arith(IOp::Srl, d, a, s));
        pool.give(s);
        return Ok(());
    }
    let m = pool.take()?;
    ops.push(Op::li(m, magic));
    ops.push(Op::i_arith(IOp::Mulhu, d, a, m));
    if more & 0x40 != 0 {
        // `t = ((a - q) >> 1) + q`, then the final shift into `d`.
        pool.give(m);
        let t = pool.take()?;
        let one = pool.take()?;
        ops.push(Op::i_arith(IOp::Sub, t, a, d));
        ops.push(Op::li(one, 1));
        ops.push(Op::i_arith(IOp::Srl, t, t, one));
        pool.give(one);
        ops.push(Op::i_arith(IOp::Add, t, t, d));
        let s = pool.take()?;
        ops.push(Op::li(s, u32::from(more & 0x1f)));
        ops.push(Op::i_arith(IOp::Srl, d, t, s));
        pool.give(s);
        pool.give(t);
    } else {
        pool.give(m);
        let s = pool.take()?;
        ops.push(Op::li(s, u32::from(more & 0x1f)));
        ops.push(Op::i_arith(IOp::Srl, d, d, s));
        pool.give(s);
    }
    Ok(())
}

impl RequestPlan {
    /// Resolve the plan for requests of `unit_bytes` against `block`: one
    /// `Lw` of the page size and one division, before any request. The
    /// division is by the compile-time `unit_bytes`, so it is the
    /// multiply-high sequence ([`emit_udiv_const`]), never the divide
    /// instruction tt-metal's reader also avoids.
    fn setup(ops: &mut Vec<Op>, pool: &mut Pool, block: i32, unit_bytes: u32) -> Result<RequestPlan, ttStatus> {
        let plan = RequestPlan { page: reg::S10, units: reg::S11 };
        ops.push(Op::lw(plan.page, reg::A0, block + crate::passes::mover::interleaved_page()));
        emit_udiv_const(ops, pool, plan.units, plan.page, unit_bytes)?;
        Ok(plan)
    }
}

/// The two NoC requests of one narrow row unit: the parameter's pages are
/// tile-major, so a row is not contiguous there. It is sixteen elements in the
/// face row `row` of the tile and sixteen more in the same row of the next face
/// — tt-metal's tiled row order, the one `gather_reader_tiled.cpp` walks for its
/// face-order element addresses. A row page keeps the unit contiguous, so the two
/// halves sit next to each other; a tile page keeps it in the tile's own layout
/// (row 0, or the lane's row for an assembly), which is what an `Src` reader
/// reads without an unpack.
///
/// `value` holds the unit's index in the access's units; it is consumed (its
/// register comes back in the pool). The parameter side is gathered, the cb
/// side is not.
pub(super) fn narrow_pair(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    inbound: bool,
    cb: CbId,
    block: i32,
    dtype: crate::dtype::DType,
    page_unit: RegShape,
    page_bytes: u32,
    run: crate::dtype::Dim,
    value: u8,
    lane: Option<u8>,
    cb_row: Option<u32>,
    target: Target,
    plan: Option<&RequestPlan>,
) -> Result<(), ttStatus> {
    let el = dtype.bytes();
    // A request's two addresses must be congruent mod 64 for a read
    // (tt-isa's `dm::error::ALIGNMENT`, `dram::ALIGN`). A row's half is sixteen
    // elements: 64 bytes of f32, always 64-aligned, but 32 bytes of bf16, whose
    // DRAM offset is 32 when the row is odd. So a bf16 half-row read cannot be
    // congruent with a tile row, and is refused rather than emitted as a request
    // the hardware calls undefined; a write needs only mod 16, so a bf16 scatter
    // is fine.
    if inbound && el == 2 {
        eprintln!(
            "libskamandros: {}: inbound row unit of {dtype:?} (element {el} bytes): a bf16 half-row is 32 bytes, not 64-congruent with a tile row",
            ttStatus::TT_TODO_ACCESS_SHAPE
        );
        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
    }
    // A face is 16x16 elements, a face row sixteen of them, a page a whole tile.
    let face = 256 * el;
    let row_bytes = 16 * el;
    let half = 16 * el;
    // One face run's length: `m` rows of half-rows, 64 B a row for f32 and
    // 32 B for bf16. A single row (`run == 1`) keeps today's 64/32 bytes.
    let run_bytes = run.checked_mul(half).ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
    /// `out = ((in % 32) / 16) * b + ((in % 32) % 16) * c` — the byte of row
    /// `in` inside its page: the tiled order's face and element placement. The
    /// page itself is `in / 32`, kept separate so the page index stays small
    /// (see [`interleaved_address`]).
    fn row_within(ops: &mut Vec<Op>, pool: &mut Pool, input: u8, out: u8, b: u32, c: u32) -> Result<(), ttStatus> {
        let thirty_two = pool.take()?;
        ops.push(Op::li(thirty_two, 32));
        let row = pool.take()?;
        ops.push(Op::i_arith(IOp::Rem, row, input, thirty_two));
        let pair = pool.take()?;
        ops.push(Op::li(thirty_two, 16));
        ops.push(Op::i_arith(IOp::Div, pair, row, thirty_two));
        ops.push(Op::li(thirty_two, b));
        ops.push(Op::i_arith(IOp::Mul, out, pair, thirty_two));
        pool.give(pair);
        ops.push(Op::li(thirty_two, 16));
        ops.push(Op::i_arith(IOp::Rem, row, row, thirty_two));
        ops.push(Op::li(thirty_two, c));
        ops.push(Op::i_arith(IOp::Mul, row, row, thirty_two));
        ops.push(Op::i_arith(IOp::Add, out, out, row));
        pool.give(row);
        pool.give(thirty_two);
        Ok(())
    }
    // The parameter side: the page the row names and its place inside that
    // page. The row index is divided by 32 (the rows in a page) into a small
    // page index, and the byte inside the page is its remainder, so the
    // channel division happens on the page index before the page-size
    // multiply (see [`interleaved_address`]).
    let page_index = pool.take()?;
    let thirty_two = pool.take()?;
    ops.push(Op::li(thirty_two, 32));
    ops.push(Op::i_arith(IOp::Div, page_index, value, thirty_two));
    pool.give(thirty_two);
    let within = pool.take()?;
    row_within(ops, pool, value, within, 2 * face, row_bytes)?;
    let second = pool.take()?;
    ops.push(Op::li(second, face));
    ops.push(Op::i_arith(IOp::Add, second, within, second));
    // The cb side's offset counts rows. Fold it into one byte offset from the
    // buffer's base: `page * page_bytes + row_byte`. A tile page holds 32 rows,
    // a row page one. Keeping it in one register leaves the mover's pool as
    // free as it was before the page was named.
    let rows_per_page: u32 = if page_unit == RegShape::Tile { 32 } else { 1 };
    let cb_reg = pool.take()?;
    match lane {
        Some(counter) => {
            if rows_per_page == 1 {
                let s = pool.take()?;
                ops.push(Op::li(s, page_bytes));
                ops.push(Op::i_arith(IOp::Mul, cb_reg, counter, s));
                pool.give(s);
            } else {
                row_within(ops, pool, counter, cb_reg, 2 * face, row_bytes)?;
                let d = pool.take()?;
                let s = pool.take()?;
                ops.push(Op::li(s, rows_per_page));
                ops.push(Op::i_arith(IOp::Div, d, counter, s));
                ops.push(Op::li(s, page_bytes));
                ops.push(Op::i_arith(IOp::Mul, d, d, s));
                ops.push(Op::i_arith(IOp::Add, cb_reg, cb_reg, d));
                pool.give(s);
                pool.give(d);
            }
        }
        None => {
            let n = cb_row.unwrap_or(0);
            let byte = if rows_per_page == 1 {
                n.saturating_mul(page_bytes)
            } else {
                let row = n % rows_per_page;
                let within = (row / 16) * (2 * face) + (row % 16) * row_bytes;
                (n / rows_per_page).saturating_mul(page_bytes).saturating_add(within)
            };
            ops.push(Op::li(cb_reg, byte));
        }
    }
    emit_request(ops, pool, inbound, cb, block, run_bytes, page_index, Some(within), Some(cb_reg), target, None, None, plan)?;
    // The second half: the next face on the parameter side, and the next face's
    // row (or the elements after the first sixteen) on the cb side.
    let step = pool.take()?;
    ops.push(Op::li(step, if page_unit == RegShape::Tile { face } else { half }));
    ops.push(Op::i_arith(IOp::Add, cb_reg, cb_reg, step));
    pool.give(step);
    emit_request(ops, pool, inbound, cb, block, run_bytes, page_index, Some(second), Some(cb_reg), target, None, None, plan)?;
    pool.give(cb_reg);
    pool.give(second);
    pool.give(within);
    pool.give(page_index);
    Ok(())
}

/// The address of one request to a striped parameter, resolved on the core.
///
/// This is tt-metal's interleaved address generator on the core
/// (`InterleavedAddrGen::get_noc_addr`, `dataflow_api_addrgen.h:299-303`): the
/// page id picks the channel (`page % channels`), its stripe number picks the
/// offset inside the channel (`(page / channels) * page_bytes`), the byte
/// inside the page is added, and the channel's base is added to that offset for
/// the low word of the NoC address; the channel's endpoint is the high word
/// (`get_noc_addr_from_bank_id`, `:516-535`). The `(offset, endpoint)` pair is
/// this tensor's slot in the argument block.
///
/// The IR index counts units of the access shape, and a parameter page
/// (`page_bytes`, the host allocator's interleave granularity) can hold more
/// than one: zyx allocates 4096-byte pages for every dtype, so a bf16 tile
/// (2048 bytes) is half a page. The page id is `index / units_per_page` and the
/// byte inside it is `(index % units_per_page) * unit_bytes`; both are small.
/// A narrow row already names its page and its place in it, so it passes both.
///
/// The page-to-channel step happens *before* the page-size multiply, exactly as
/// tt-metal does with a page id (`get_bank_offset_index(id)` then
/// `bank_offset_index * aligned_page_size`). That matters on the 32-bit cores:
/// the tensor's whole byte offset (`page * page_bytes`) reaches 2^31 at a 2 GiB
/// tensor, and RV32's `DIV` is signed, so a byte offset above 2^31 divided by
/// the page size is a negative page id. `(page / channels) * page_bytes` is the
/// tensor's bytes on one channel, which a 4080 MiB Blackhole channel holds in
/// 32 bits. Never form the whole tensor's byte offset first.
pub(super) fn interleaved_address(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    block: i32,
    index: u8,
    unit_bytes: u32,
    within: Option<u8>,
    plan: Option<&RequestPlan>,
) -> Result<(u8, u8), ttStatus> {
    // A planned copy resolved its page size (and its units per page) once,
    // before its first request; an unplanned one resolves them per request.
    // The bank count is always a per-request load: it is one `Lw`, while the
    // hoisted units division is the expensive one. A planned register is
    // never given back to the pool.
    let (page_bytes, planned) = match plan {
        Some(plan) => (plan.page, true),
        None => {
            let page_bytes = pool.take()?;
            ops.push(Op::lw(page_bytes, reg::A0, block + crate::passes::mover::interleaved_page()));
            (page_bytes, false)
        }
    };
    // The channel count is one word of the launch head, shared by every
    // parameter, not a per-tensor block word.
    let banks = pool.take()?;
    ops.push(Op::lw(banks, reg::A0, crate::passes::mover::ARG_BANKS));
    // The tensor page and the byte inside it.
    let (page_id, inside, owned) = match within {
        // A narrow row names its page and its place inside it already.
        Some(within) => (index, within, None),
        None => {
            // A planned copy holds `page_bytes / unit_bytes` in its plan;
            // an unplanned one divides it per request.
            let units = match plan {
                Some(plan) => plan.units,
                None => {
                    let units = pool.take()?;
                    ops.push(Op::li(units, unit_bytes));
                    ops.push(Op::i_arith(IOp::Div, units, page_bytes, units));
                    units
                }
            };
            let page_id = pool.take()?;
            let inside = pool.take()?;
            // Whole-page units (the common case: one unit is one page) skip
            // the divide/screen entirely: page_id is the index, the inside
            // byte is 0. The branch is patched once the slow path is emitted.
            // The multiply below uses its own temp for `unit_bytes`: writing
            // it into `units` clobbered a planned copy's S11 ratio register,
            // corrupting every later request of the same plan.
            let ub = pool.take()?;
            ops.push(Op::li(ub, unit_bytes));
            let one = pool.take()?;
            ops.push(Op::li(one, 1));
            let slow = ops.len();
            ops.push(Op::Bne { a: units, b: one, imm: 0 });
            pool.give(one);
            ops.push(Op::i_arith(IOp::Add, page_id, index, reg::ZERO));
            ops.push(Op::li(inside, 0));
            let done = ops.len();
            ops.push(Op::Bne { a: reg::ZERO, b: reg::ZERO, imm: 0 });
            let slow_at = ops.len();
            if let Op::Bne { imm, .. } = &mut ops[slow] {
                *imm = ((slow_at - slow) * 4) as i32;
            }
            ops.push(Op::i_arith(IOp::Div, page_id, index, units));
            ops.push(Op::i_arith(IOp::Mul, inside, page_id, units));
            ops.push(Op::i_arith(IOp::Sub, inside, index, inside));
            ops.push(Op::i_arith(IOp::Mul, inside, inside, ub));
            let end_at = ops.len();
            if let Op::Bne { imm, .. } = &mut ops[done] {
                *imm = ((end_at - done) * 4) as i32;
            }
            pool.give(ub);
            // A planned `units` register belongs to the plan, not the pool.
            if plan.is_none() {
                pool.give(units);
            }
            (page_id, inside, Some(inside))
        }
    };
    // tt-metal's `get_bank_offset_index` (page / banks) and `get_bank_index`
    // (page % banks), then the stripe's offset in the channel.
    let stripe = pool.take()?;
    let bank = pool.take()?;
    // One divide, not two: the bank is the remainder of the stripe division
    // (`page_id - stripe * banks`, tt-metal's `get_bank_index` spelling),
    // which trades the second ~20-cycle divide for a multiply and subtract.
    ops.push(Op::i_arith(IOp::Div, stripe, page_id, banks));
    ops.push(Op::i_arith(IOp::Mul, bank, stripe, banks));
    ops.push(Op::i_arith(IOp::Sub, bank, page_id, bank));
    // `stripe` becomes the in-channel byte offset in place: `*= page_bytes`,
    // then `+= inside`. Reusing it is what keeps this vector one register
    // short of the mover pool's limit, which a request's command-buffer base
    // needs.
    ops.push(Op::i_arith(IOp::Mul, stripe, stripe, page_bytes));
    ops.push(Op::i_arith(IOp::Add, stripe, stripe, inside));
    // The page, its inside byte, the argument page and the bank count are
    // spent; only the channel and the in-channel offset remain. A planned
    // page register belongs to the plan, not the pool.
    pool.give(banks);
    if !planned {
        pool.give(page_bytes);
    }
    if let Some(inside) = owned {
        pool.give(inside);
        pool.give(page_id);
    }
    // The bank's endpoint is one word of the head's channel table, at offset
    // `4 * bank` from A0; the low word is the tensor's one base plus the
    // in-bank offset.
    let four = pool.take()?;
    ops.push(Op::li(four, 4));
    ops.push(Op::i_arith(IOp::Mul, bank, bank, four));
    ops.push(Op::i_arith(IOp::Add, bank, reg::A0, bank));
    pool.give(four);
    let hi = pool.take()?;
    ops.push(Op::lw(hi, bank, 0));
    let lo = pool.take()?;
    ops.push(Op::lw(lo, reg::A0, block));
    ops.push(Op::i_arith(IOp::Add, lo, lo, stripe));
    pool.give(bank);
    pool.give(stripe);
    Ok((lo, hi))
}

/// Take a register holding the cb's page-zero address: `LIMIT - SIZE`, the
/// buffer's own base. The fifo pointer paces circular-buffer operations; it does not address.
/// `LOAD`/`STORE` build the same base in `emit_cb_base`, and `expand`/`copy`
/// use this one, so every emitter names a page the one way the IR means it:
/// `base + index * unit_bytes`.
pub(super) fn push_cb_base(ops: &mut Vec<Op>, pool: &mut Pool, cb: CbId) -> Result<u8, ttStatus> {
    use crate::riscv::cb::{LIMIT, SIZE, STRIDE};
    let base = pool.take()?;
    let size = pool.take()?;
    let at = (u32::from(cb.0) * STRIDE) as i32;
    ops.push(Op::lw(base, reg::A6, at + LIMIT));
    ops.push(Op::lw(size, reg::A6, at + SIZE));
    ops.push(Op::i_arith(IOp::Sub, base, base, size));
    pool.give(size);
    Ok(base)
}

/// The byte address an `expand`/`expand_pull` moves: the cb's page `offset`,
/// which is the page `load`/`store`/`copy` name (`base + index * unit_bytes`),
/// on both the leader's source and every receiver's landing page. A constant
/// index folds to one add; a run-time one is evaluated on this mover's own loop
/// counters, so `offset` may be a loop expression (a block slot).
pub(super) fn expand_block_addr(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    cb: CbId,
    offset: OpId,
    page_bytes: u32,
    cbs: &crate::slab::Slab<CbId, crate::kernel::Cb>,
) -> Result<u8, ttStatus> {
    let addr = push_cb_base(ops, pool, cb)?;
    match k.const_i32(offset) {
        Some(n) if n >= 0 => {
            let bytes = u32::try_from(n).ok().and_then(|n| n.checked_mul(page_bytes)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            if bytes != 0 {
                let at = pool.take()?;
                ops.push(Op::li(at, bytes));
                ops.push(Op::i_arith(IOp::Add, addr, addr, at));
                pool.give(at);
            }
        }
        _ => {
            let index = pool.take()?;
            scalar_with(k, ops, param, loops, offset, index, pool, &MOVER_INDEX, plan, cbs)?;
            let scale = pool.take()?;
            ops.push(Op::li(scale, page_bytes));
            ops.push(Op::i_arith(IOp::Mul, index, index, scale));
            ops.push(Op::i_arith(IOp::Add, addr, addr, index));
            pool.give(scale);
            pool.give(index);
        }
    }
    Ok(addr)
}

/// One NoC request as the mover's own program: the parameter's range base plus
/// the access unit index in `page` (whose parameter page and inside byte
/// [`interleaved_address`] resolves), the cb's page pointer, the ten initiator
/// registers, the trigger, and the two spins that wait for the hardware to take
/// the request and for the transaction to complete.
///
/// A lane's request is one span of the page past the one before it, so
/// `cb_offset` is that span as a byte offset added to the page pointer: a
/// whole page per lane for a tile unit, and the unit's own row (or its place in
/// the contiguous page) for a narrow one.
pub(super) fn emit_request(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    inbound: bool,
    cb: CbId,
    block: i32,
    bytes: u32,
    page: u8,
    within: Option<u8>,
    cb_offset: Option<u8>,
    target: Target,
    cb_page: Option<u32>,
    cb_page_reg: Option<u8>,
    plan: Option<&RequestPlan>,
) -> Result<(), ttStatus> {
    match target {
        Target::Quasar => emit_request_quasar(ops, pool, inbound, cb, block, bytes, page, within, cb_offset, cb_page, cb_page_reg),
        Target::Blackhole => {
            use tt_isa::arch::blackhole::noc::niu::{CMD_RD, CMD_WR, RESP_MARKED, STATIC_VC_1, initiator};
            if bytes == 0 || bytes > tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES {
                eprintln!(
                    "libskamandros: {}: request of {bytes} bytes from cb {cb:?} (block {block}, page register {page}) is outside 1..={}",
                    ttStatus::TT_ERROR_NOC_REQUEST_BYTES,
                    tt_isa::arch::blackhole::noc::niu::MAX_REQUEST_BYTES
                );
                return Err(ttStatus::TT_ERROR_NOC_REQUEST_BYTES);
            }
            // The command buffer is polled *before* it is assembled, as tt-metal does
            // (`ncrisc_noc_fast_read`: `while (!noc_cmd_buf_ready(noc, cmd_buf));`,
            // then the TARG/RET/CTRL/LEN stores, `NOC_CMD_CTRL` last, no poll after;
            // `noc_nonblocking_api.h`). Writing the registers first and polling after
            // races the previous request: while it is still unaccepted the NIU reads
            // its TARG/RET words, and a back-to-back copy re-writes them, so that
            // request is answered somewhere else or never answered at all -- the
            // `niu_drain` then waits for a response nothing will send.
            let bias = if inbound { cmd_buf_bias(CMD_BUF_READ) } else { 0 };
            add_imm(ops, reg::T5, bias);
            niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
            // A parameter is one base and one page; the head's channel count and
            // endpoint table resolve the bank. See [`interleaved_address`].
            let (lo, hi) = interleaved_address(ops, pool, block, page, bytes, within, plan)?;
            // A read from DRAM publishes into the cb; a write to DRAM drains it. Both
            // start at the buffer's own page-zero base; the index the copy names is an
            // page of that buffer.
            let page = push_cb_base(ops, pool, cb)?;
            if let Some(offset) = cb_offset {
                ops.push(Op::i_arith(IOp::Add, page, page, offset));
            }
            // The page a block's copy fills, as a byte offset from the reservation's
            // base: `copy 32,32 %ba [3]` fills page 3. It is added here rather than
            // carried as a register so it costs nothing while the request's addresses
            // are being resolved, which is where the mover's pool is tightest.
            if let Some(bytes) = cb_page {
                let step = pool.take()?;
                ops.push(Op::li(step, bytes));
                ops.push(Op::i_arith(IOp::Add, page, page, step));
                pool.give(step);
            }
            // The page a block's copy fills, when the index is a loop value: the page
            // must be placed by `index * page_bytes` on top of the reservation's reg::T5,
            // because the base only moves per circular-buffer operation. tt-metal's reader walks a block
            // exactly this way (`cb_reserve_back(in0_block_num_tiles)` then one
            // `noc_async_read_page` per tile, `reader_bmm_tile_layout.cpp`).
            if let Some(offset) = cb_page_reg {
                ops.push(Op::i_arith(IOp::Add, page, page, offset));
            }
            // `TARG_ADDR` is the request's source and `RET_ADDR` its destination: a
            // read has the parameter as source and L1 as destination, a write the other
            // way round. The high word is this tile's NOC word, staged by the prologue.
            let stores = if inbound {
                [
                    (initiator::TARG_ADDR_LO, lo),
                    (initiator::TARG_ADDR_MID, reg::ZERO),
                    (initiator::TARG_ADDR_HI, hi),
                    (initiator::RET_ADDR_LO, page),
                    (initiator::RET_ADDR_MID, reg::ZERO),
                    (initiator::RET_ADDR_HI, reg::T3),
                ]
            } else {
                [
                    (initiator::TARG_ADDR_LO, page),
                    (initiator::TARG_ADDR_MID, reg::ZERO),
                    (initiator::TARG_ADDR_HI, reg::T3),
                    (initiator::RET_ADDR_LO, lo),
                    (initiator::RET_ADDR_MID, reg::ZERO),
                    (initiator::RET_ADDR_HI, hi),
                ]
            };
            for (at, value) in stores {
                ops.push(Op::sw(value, reg::T5, at as i32));
            }
            pool.give(lo);
            pool.give(hi);
            // tt-metal's `noc_reads_num_issued[noc] += 1` for a read and
            // `noc_nonposted_writes_acked[noc] += 1` for a write: the software count is
            // advanced at issue, so the barrier's target is ahead of the NIU counter
            // until the response or acknowledgement arrives.
            ops.push(Op::Increment { reg: reg::S5 });
            let ctrl = if inbound { CMD_RD } else { CMD_WR } | RESP_MARKED | STATIC_VC_1;
            let words = [
                ((crate::passes::mover::TXN.index() as u32) << 10, initiator::PACKET_TAG),
                (ctrl, initiator::CTRL),
                (bytes, initiator::AT_LEN_BE),
            ];
            for (word, at) in words {
                ops.push(Op::li(page, word));
                ops.push(Op::sw(page, reg::T5, at as i32));
            }
            ops.push(Op::sw(reg::ZERO, reg::T5, initiator::AT_DATA as i32));
            ops.push(Op::li(page, 1));
            ops.push(Op::sw(page, reg::T5, initiator::CMD_CTRL as i32));
            // The request is not waited for here: the cb's circular-buffer operation ([`drain_niu`]) is
            // where the page changes hands, so a block's requests are in flight
            // together (tt-metal's `reader_bmm_tile_layout.cpp`: issue a block, one
            // barrier, one push).
            pool.give(page);
            add_imm(ops, reg::T5, -bias);
            Ok(())
        }
    }
}

/// One NoC request as a Quasar mover's program: the same address in each
/// register, staged in an overlay command buffer through RoCC instructions,
/// fired, and waited for by the overlay's own completion counter.
///
/// This is tt-metal's `ncrisc_noc_fast_read` / `ncrisc_noc_fast_write`
/// (`internal/tt-2xx/quasar/noc_nonblocking_api_v2.h:32-125`): `MISC`, the two
/// virtual channels, the source and destination address with the coordinate
/// that names their tile, the length, then the issue. A read answers on the
/// read-data VC and its return coordinate is this tile; a write's source is
/// local. `MISC_WRITE` marks a write, and a read leaves `MISC` at zero.
///
/// Completion is `ncrisc_noc_reads_flushed` / `ncrisc_noc_nonposted_writes_sent`
/// (`noc_cmd_buf_common.h:487-509`): `scmdbuf_tr_ack` counts transactions that
/// are not yet acknowledged, `scmdbuf_wr_sent` counts writes not yet read out of
/// L1, and zero is the flush.
pub(super) fn emit_request_quasar(
    ops: &mut Vec<Op>,
    pool: &mut Pool,
    inbound: bool,
    cb: CbId,
    block: i32,
    bytes: u32,
    page: u8,
    within: Option<u8>,
    cb_offset: Option<u8>,
    cb_page: Option<u32>,
    cb_page_reg: Option<u8>,
) -> Result<(), ttStatus> {
    use crate::quasar_mover::{MISC_WRITE, READ_BUFFER, REQ_VC, RESP_VC_READ, RESP_VC_WRITE, WRITE_BUFFER, register};
    if bytes == 0 || bytes > crate::quasar_mover::MAX_BYTES {
        eprintln!(
            "libskamandros: {}: Quasar request of {bytes} bytes from cb {cb:?} (block {block}, page register {page}) is outside 1..={}",
            ttStatus::TT_ERROR_NOC_REQUEST_BYTES,
            crate::quasar_mover::MAX_BYTES
        );
        return Err(ttStatus::TT_ERROR_NOC_REQUEST_BYTES);
    }
    let buffer = if inbound { READ_BUFFER } else { WRITE_BUFFER };
    // `li tmp, value; cmdbuf_wr_reg buffer, register, tmp`, with `tmp` given
    // straight back: a command-buffer register is written from a GPR, so a
    // constant costs two instructions.
    fn staged(ops: &mut Vec<Op>, pool: &mut Pool, buffer: u8, register: u8, value: u32) -> Result<(), ttStatus> {
        let tmp = pool.take()?;
        ops.push(Op::Li { reg: tmp, value });
        ops.push(Op::cmdbuf_wr_reg(buffer, register, tmp));
        pool.give(tmp);
        Ok(())
    }
    // The transaction's kind and its two virtual channels, which tt-metal stages
    // first so that an address register is never live while they are formed.
    staged(ops, pool, buffer, register::MISC, if inbound { 0 } else { MISC_WRITE })?;
    staged(ops, pool, buffer, register::REQ_VC, REQ_VC)?;
    staged(ops, pool, buffer, register::RESP_VC, if inbound { RESP_VC_READ } else { RESP_VC_WRITE })?;
    // A parameter is one base and one page: the address is resolved on the
    // core from the page index and the head's channel table. See
    // [`interleaved_address`].
    let (lo, hi) = interleaved_address(ops, pool, block, page, bytes, within, None)?;
    let page = push_cb_base(ops, pool, cb)?;
    if let Some(offset) = cb_offset {
        ops.push(Op::i_arith(IOp::Add, page, page, offset));
    }
    // The cb page the copy names, as on Blackhole (`emit_request`): a constant
    // byte offset, or a loop value's register. Without it every copy on this
    // path lands in page 0 of the buffer.
    if let Some(bytes) = cb_page {
        let step = pool.take()?;
        ops.push(Op::li(step, bytes));
        ops.push(Op::i_arith(IOp::Add, page, page, step));
        pool.give(step);
    }
    if let Some(offset) = cb_page_reg {
        ops.push(Op::i_arith(IOp::Add, page, page, offset));
    }
    // This tile's packed coordinate, which a transaction names as its local
    // end. `t3` is the mover's reserved coordinate register — the same one
    // Blackhole's request writes its high words from, loaded in that prologue
    // and here on demand, because the staging below already holds every register
    // the pool has.
    let me = reg::T3;
    // `LoadArg`'s offset is in bytes; `ARG_TILE` is the word index of this
    // tile's coordinate in the argument block (12 words in).
    ops.push(Op::LoadArg { reg: me, arg: (crate::passes::mover::ARG_TILE * 4) as i32 });
    // The remote end carries the coordinate that names its tile; the local end
    // carries this one.
    let (src_addr, src_coord, dst_addr, dst_coord) = if inbound { (lo, hi, page, me) } else { (page, me, lo, hi) };
    for (register, value) in [
        (register::SRC_ADDR, src_addr),
        (register::SRC_COORD, src_coord),
        (register::DEST_ADDR, dst_addr),
        (register::DEST_COORD, dst_coord),
    ] {
        ops.push(Op::cmdbuf_wr_reg(buffer, register, value));
    }
    pool.give(lo);
    pool.give(hi);
    staged(ops, pool, buffer, register::LEN_BYTES, bytes)?;
    ops.push(Op::CmdbufIssue { buffer });
    // The hardware has taken the request: wait for the transfer to land.
    ops.push(Op::rocc_poll(!inbound, page));
    pool.give(page);
    Ok(())
}

/// The mover's NoC barrier: wait until every request this core issued has
/// completed. It is tt-metal's `noc_async_read_barrier` before `push_back`
/// (`reader_bmm_tile_layout.cpp:110`) and before a multicast send
/// (`reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:352-353`), and its
/// `noc_async_write_barrier` before `pop_front`: a page changes hands only
/// when the NoC is done with it.
///
/// That is why a request is not drained when it is issued. Issuing several and
/// waiting once is what lets the NoC hold more than one request, which is the
/// difference between a round trip per page and a block in flight; the two
/// places the order is observable are the cb circular-buffer operation and a fan-out that
/// sends the pages it just read.
pub(super) fn drain_niu(m: &mut Kernel, core: Core) {
    let op = match core {
        // The unpacker's cb is filled by the reader's DRAM reads, so the page
        // may only be published once those reads have answered: tt-metal's
        // `noc.async_read_barrier` before `push_back`
        // (`reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:352`).
        Core::Reader => niu_drain(),
        // The writer's pages are released only once its DRAM writes have been
        // acknowledged. The NIU reports that in `WR_ACK_RECEIVED` (tt-metal's
        // `noc_nonposted_writes_acked`, seeded at start and advanced at every
        // issue) and in the per-ID completion level the firmware's own
        // `drain` waits on. The barrier completes on either; the level is
        // trusted only after being seen non-zero, because zero is also its
        // pre-issue value.
        Core::Writer => Op::niu_writes_flushed(
            tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED as i32,
            reg::S5,
            tt_isa::arch::blackhole::noc::niu::reqs_outstanding(crate::passes::mover::TXN) as i32,
        ),
        Core::Unpack | Core::Math | Core::Pack => {
            unreachable!("the cb operations belong to the two movers")
        }
    };
    m.push(core, op);
}

/// Do two loop nests name the same scope? The mover rebuilds every loop per
/// segment, so an expansion's arrival in the reader and its `DONE` count at
/// the compute's `Pop` never share ids. The nests are the same when they are
/// as deep and every pair of loops folds to the same bound -- a run-time bound
/// is the same scope on both sides, exactly as [`crate::sync_cbs`]'s
/// `same_scope` reads the clones.
pub(super) fn same_nest(k: &Kernel, a: &[OpId], b: &[OpId]) -> Result<bool, ttStatus> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b) {
        if x == y {
            continue;
        }
        let (Op::VirtLoop { bound: ba, .. }, Op::VirtLoop { bound: bb, .. }) = (k.at(*x), k.at(*y)) else {
            return Err(crate::status::internal_bug("lower: a recorded expand nest is not a loop"));
        };
        let same = match (k.const_i32(*ba), k.const_i32(*bb)) {
            (Some(p), Some(q)) => p == q,
            (None, None) => true,
            _ => false,
        };
        if !same {
            return Ok(false);
        }
    }
    Ok(true)
}

/// [`drain_niu`] as a machine op, for the sites that emit into an `ops` list
/// rather than a machine kernel: a multicast's source is the leader's own reads,
/// so the barrier belongs between the copies and the send.
pub(super) fn niu_drain() -> Op {
    // A read barrier is tt-metal's `noc_async_read_barrier`: every read this
    // NIU issued has answered (`ncrisc_noc_reads_flushed`). The per-ID
    // `REQS_OUTSTANDING` counter is write completion -- a broadcast leaves it
    // at `1 - recipients` -- so it is not this barrier's counter, and a launch
    // that found it non-zero would spin on a value nothing will clear.
    use tt_isa::arch::blackhole::noc::niu;
    Op::NiuReadsFlushed {
        received: niu::RD_RESP_RECEIVED as i32,
        // The reader's issued count, seeded from this same counter when the
        // program starts and stepped by every `emit_request` (`s5` is outside
        // both the mover's loop pairs and its request pool).
        issued: reg::S5,
    }
}

pub(super) fn run(k: &mut Kernel, data_base: u32) -> Result<(), ttStatus> {
    let target = k.target;
    let (rewritten, strips) = match target {
        Target::Blackhole => match u32::try_from(crate::runtime::dram_channels().len()).ok().filter(|banks| *banks > 0) {
            Some(banks) => strip_blocks(k, banks)?,
            None => (None, Strips::default()),
        },
        Target::Quasar => (None, Strips::default()),
    };
    if let Some(rewritten) = rewritten {
        *k = rewritten;
    }
    let a = analyze(k, data_base, target)?;
    install_metadata(k, &a.base);
    let plan = &a.plan;
    let param = &a.param;
    let alloc = &a.alloc;
    let packer_fill = &a.packer_fill;
    let expanded_cbs = &a.expanded_cbs;
    let push_sites = &a.push_sites;
    let matmul_use = &a.matmul_use;
    let non_matmul_use = &a.non_matmul_use;
    let other_use = &a.other_use;
    let wide = a.wide;
    let acc_mask = a.acc_mask.clone();
    let entries = virtual_ops(k);
    let mut m = a.emit_kernel();

    let mut loops: Vec<OpId> = Vec::new();
    let mut mover: Option<Core> = Some(Core::Reader);
    let mut expand_arrival: Vec<(CbId, usize, Vec<crate::kernel::OpId>)> = Vec::new();
    let mut expand_done_owed: Vec<(CbId, usize, Vec<crate::kernel::OpId>)> = Vec::new();
    let mut later_writes = a.later_writes.clone();
    let mut compute_loop_at: Vec<OpId> = Vec::new();
    let mut loop_waits: BTreeMap<OpId, Vec<(Core, Op)>> = BTreeMap::new();
    for (at, op) in entries.iter() {
        let at = *at;
        let value = at;
        match *op {
            Op::VirtLoop { .. } => {
                compute_loop_at.push(value);
                loops.push(value);
            }
            Op::VirtEndLoop => {
                loops.pop();
                compute_loop_at.pop();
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
                Op::Wait { cb, n } | Op::Pop { cb, n } => {
                    let cb = cb_id(*plan.cb.get(&cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?);
                    let op = if matches!(*op, Op::Wait { .. }) {
                        Op::CbWait { cb, n }
                    } else {
                        Op::CbPop { cb, n }
                    };
                    let core = match mover {
                        Some(Core::Writer) => Core::Writer,
                        _ => Core::Unpack,
                    };
                    if matches!(op, Op::CbPop { .. }) && core == Core::Writer {
                        drain_niu(&mut m, core);
                    }
                    // A DONE count owed by an arrival a matmul waited for: the Pop
                    // sits after the last use, so counting here runs after the
                    // last unpack of this expand's pages. Only at the expand's
                    // rate: the recorded nest is the arrival's, and a Pop in any
                    // other nest would count the wrong number of DONEs for these
                    // arrivals.
                    if matches!(op, Op::CbPop { .. })
                        && let Some(pos) = {
                            let mut found = None;
                            for (i, (c, _, nest)) in expand_done_owed.iter().enumerate() {
                                if *c == cb && same_nest(k, nest, &loops)? {
                                    found = Some(i);
                                    break;
                                }
                            }
                            found
                        }
                    {
                        let (_, site, _) = expand_done_owed.remove(pos);
                        let mut words = Vec::new();
                        let mut scratch = Pool::new(&SCRATCH);
                        let sbase = site_base(&mut words, &mut scratch, site)?;
                        let done = scratch.take()?;
                        site_addr(&mut words, done, sbase, SITE_DONE)?;
                        incr_word(&mut words, &mut scratch, done)?;
                        scratch.give(done);
                        scratch.give(sbase);
                        for op in words {
                            m.push(core, op);
                        }
                    }
                    m.push(core, op);
                    break 'arm;
                }
                Op::Reserve { cb, n } | Op::Push { cb, n } => {
                    let cb = cb_id(*plan.cb.get(&cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?);
                    let op = if matches!(*op, Op::Reserve { .. }) {
                        Op::CbReserve { cb, n }
                    } else {
                        Op::CbPush { cb, n }
                    };
                    let core = match mover {
                        Some(Core::Reader) => Core::Reader,
                        _ => Core::Pack,
                    };
                    if matches!(op, Op::CbPush { .. }) && core == Core::Reader {
                        drain_niu(&mut m, core);
                    }
                    m.push(core, op.clone());
                    // A push publishing an expand's page raises the packer's fill
                    // signal for the expand's site, on this same core, right after
                    // the push: the leader's send waits for it, so the multicast
                    // always reads the page this push published. Which sites this
                    // push fills is claimed up front (the k-th expand of its cb
                    // pairs with the k-th push, in program order); the arrival
                    // FIFO is the load arm's alone, so this hook never consumes
                    // it. The scratch pool is the core's own: the mover pool
                    // overlaps the compute roles' loop counters (`A7` is their
                    // second level), and the compute scratch overlaps the movers'
                    // (`A2` is their first), so the wrong pool destroys the
                    // enclosing loop and wedges the tile.
                    if matches!(op, Op::CbPush { .. })
                        && let Some(sites) = push_sites.get(&at)
                    {
                        let pool_regs = match core {
                            Core::Reader => &MOVER_POOL[..],
                            _ => &SCRATCH[..],
                        };
                        let mut pool = Pool::new(pool_regs);
                        let mut words = Vec::new();
                        for site in sites {
                            let sbase = site_base(&mut words, &mut pool, *site)?;
                            let packed = pool.take()?;
                            site_addr(&mut words, packed, sbase, SITE_PACKED)?;
                            incr_word(&mut words, &mut pool, packed)?;
                            pool.give(packed);
                            pool.give(sbase);
                        }
                        for op in words {
                            m.push(core, op);
                        }
                    }
                    break 'arm;
                }
                Op::Copy { dst, src, dst_offset, src_offset, shape: access, ref span } => {
                    if strips.tails.contains(&at) {
                        break 'arm;
                    }
                    if let Some(strip) = strips.heads.get(&at) {
                        if mover != Some(Core::Reader) {
                            eprintln!(
                                "libskamandros: {}: stripped copy {at} is outside the reader segment, but the mover is {mover:?}",
                                ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT
                            );
                            return Err(ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT);
                        }
                        strip_to(k, plan, param, &loops, &mut m, strip, access)?;
                        break 'arm;
                    }
                    if let Some(core) = mover {
                        // The pair of writes into one cb page: drain after the
                        // first, so the second's response is what the page holds
                        // (`later_writes` explains the ordering). The barrier is
                        // free in the shape that needs it — one `readsflushed` in
                        // the prologue, and a reader whose copies are all distinct
                        // pages keeps byte-identical code.
                        let mut ordered = false;
                        if core == Core::Reader {
                            if let (Op::CbId { dtype, page, .. }, Some(cb)) = (k.at(dst), plan.cb.get(&dst)) {
                                let (_, _, page_bytes) = crate::dtype::unit_of(*page, *dtype)?;
                                let offset = k.const_i32(dst_offset).unwrap_or(0);
                                let page = if offset > 0 {
                                    u32::try_from(offset).ok().and_then(|n| n.checked_mul(page_bytes)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
                                } else {
                                    0
                                };
                                ordered = later_writes.remove(&(*cb, page));
                            }
                        }
                        // A writer copy draining an expand-delivered page is
                        // refused: the drain path cannot be paced. The arrival
                        // would need a GOT wait on the Writer and a DONE count
                        // at the expand's rate, but the writer DMA runs outside
                        // the unpacker's trip accounting and the two-core drain
                        // hangs on silicon (receiver arrival wait never pairs).
                        // A hang that compiles must not exist, so this refuses
                        // loudly until the drain transport is proven.
                        if core == Core::Writer
                            && let Some(&cb) = plan.cb.get(&src)
                            && expand_arrival.iter().any(|(c, _, _)| *c == cb_id(cb))
                        {
                            let _ = (at, loops.len());
                            eprintln!(
                                "libskamandros: {}: writer copy of {src} drains expanded {:?}, which has no paced lowering: the drain path hangs on silicon (two-core arrival never pairs), so the program is refused rather than launched into a wedge",
                                ttStatus::TT_TODO_COLLECTIVE,
                                cb_id(cb)
                            );
                            return Err(ttStatus::TT_TODO_COLLECTIVE);
                        }
                        copy_to(k, plan, param, &loops, &mut m, core, at, dst, src, dst_offset, src_offset, access, span)?;
                        if ordered {
                            drain_niu(&mut m, Core::Reader);
                        }
                    }
                    break 'arm;
                }
                // A collective is a read-side move: it publishes a page the reader
                // segment filled. Anywhere else the program has no page to move.
                Op::Expand { src, offset, pages, ref span, ref from } | Op::ExpandPull { src, offset, pages, ref span, ref from } => {
                    let pull = matches!(*op, Op::ExpandPull { .. });
                    let kind = if pull { "expand_pull" } else { "expand" };
                    if mover != Some(Core::Reader) {
                        eprintln!(
                            "libskamandros: {}: {kind} {src} with page count %{pages} needs the reader segment, but the mover is {mover:?}",
                            ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT
                        );
                        return Err(ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT);
                    }
                    let site = *plan.expand.get(&at).ok_or_else(|| crate::status::internal_bug(format_args!("lower: an {kind} has no site")))?;
                    expand_to(k, plan, param, &loops, &mut m, site, src, offset, pages, span, from, &mut expand_arrival, pull, packer_fill.contains(&site))?;
                    break 'arm;
                }
                Op::Roll { src, by, .. } => {
                    eprintln!("libskamandros: {}: roll {src} by {by:?} has no mover lowering", ttStatus::TT_TODO_COLLECTIVE);
                    return Err(ttStatus::TT_TODO_COLLECTIVE);
                }
                Op::Load { buffer, offset, shape: access, into } => {
                    // A seed writes an accumulator, not a value of its own: it
                    // always lands in `DstId`, in the accumulator's own rows. A block
                    // accumulator has one region per tile.
                    let seed = match into {
                        Some(acc) => Some(dst_regs(alloc, acc)?),
                        None => None,
                    };
                    if into.is_none() {
                        // A scalar load is an index read: the mover evaluates it
                        // from the page it copied, in RISC-V (see
                        // `mover::eval_value`).
                        if k.shape(value) == RegShape::Scalar {
                            break 'arm;
                        }
                        // A vector load no datapath op reads is the mover's lane
                        // bases: it reads one element per lane out of the page it just
                        // copied, so no `DstId` slot ever holds it. (The movers clone
                        // the load into their own segment to name that page, which
                        // is why a copy's index is a second such load.)
                        if !other_use.contains(&value) {
                            break 'arm;
                        }
                    }
                    let (dtype, page) = match cb_page_of(k, buffer) {
                        Some(pair) => pair,
                        None => {
                            eprintln!("libskamandros: {}: load buffer {buffer} is {:?}, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let unit_shape = access_shape(access)?;
                    // The page's shape is its layout. A narrow value that lands in
                    // `DstId` names a page that holds the value itself, contiguous.
                    // The FPU's broadcast is different: it reads `SrcB`'s row 0 (or
                    // column 0) of each face straight out of a tile page, which is
                    // tt-metal's operand layout, so a value that only an `Src`
                    // reader consumes may name a part of a tile page.
                    // A value only an `Src` reader consumes never enters `DstId`: the
                    // unpack goes straight into `SrcA`/`SrcB` at the op that reads
                    // it, and this load only reserves the page.
                    let lands_in_dst = seed.is_some() || non_matmul_use.contains(&value) || !matmul_use.contains(&value);
                    let page_shape = unit_of(page, dtype)?.0;
                    // A block is `m * n` tile pages, whatever it lands in.
                    let block_on_tiles = page_shape == RegShape::Tile && matches!(unit_shape, RegShape::Block { .. });
                    // Which page a narrow unit may name follows its consumer
                    // (`mover::page_of`). A row or column that lands in `DstId` is a
                    // page of its own, the value contiguous, because the lane body
                    // walks it as one face's two rows; one an `Src` reader consumes
                    // keeps a tile page, because the broadcast and the Matrix Unit
                    // read row 0 of each face straight out of the tile. Neither
                    // page serves the other consumer, so a narrow page has to be
                    // the one its consumers name -- and a value read both ways has
                    // no page at all, which is refused here rather than lowered
                    // with one of the two layouts.
                    if matches!(unit_shape, RegShape::Row | RegShape::Column) {
                        let src_read = matmul_use.contains(&value);
                        if src_read == lands_in_dst {
                            let _ = (at, access, page);
                            eprintln!(
                                "libskamandros: {}: load {value} {access:?} has no page: a matmul reads it = {src_read}, it lands in DstId = {lands_in_dst}",
                                ttStatus::TT_TODO_ACCESS_SHAPE
                            );
                            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                        }
                        let want = if src_read { RegShape::Tile } else { unit_shape };
                        if page_shape != want {
                            let _ = (at, access, page);
                            eprintln!(
                                "libskamandros: {}: load {value} {access:?} names page {page:?}, but its {unit_shape:?} consumer needs {want:?}",
                                ttStatus::TT_TODO_ACCESS_SHAPE
                            );
                            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                        }
                    } else if page_shape != unit_shape && !block_on_tiles {
                        let _ = (at, access, page);
                        eprintln!(
                            "libskamandros: {}: load {value} access {access:?} is {unit_shape:?}, but its page {page:?} is {page_shape:?}",
                            ttStatus::TT_TODO_ACCESS_SHAPE
                        );
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    let regs = match seed {
                        Some(regs) => regs,
                        None => dst_regs(alloc, owner(k, value))?,
                    };
                    // A narrow access that only an `Src` reader consumes needs no
                    // unpack at all: that op reads the page's own layout. A narrow
                    // value that lands in `DstId` is one x-run of its own element count,
                    // sixteen elements to a `DstId` row. A column has no lane layout
                    // yet.
                    if unit_shape == RegShape::Column && lands_in_dst {
                        let _ = (at, access);
                        eprintln!(
                            "libskamandros: {}: load {value} of column access {access:?} lands in DstId, which has no lane layout",
                            ttStatus::TT_TODO_ACCESS_SHAPE
                        );
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    if !matches!(unit_shape, RegShape::Tile | RegShape::Block { .. }) && lands_in_dst && wide && dtype == crate::dtype::DType::Bf16 {
                        // Widening is `MOVA2D`, and only its eight-row form is
                        // modeled (`MOVA2D` on `ttsim` takes eight rows), so a
                        // narrow bf16 row cannot be widened into a 32-bit `DstId`.
                        let _ = (at, access);
                        eprintln!(
                            "libskamandros: {}: load {value} {access:?} of {dtype:?} into a wide DstId: widening is MOVA2D, which is modeled only eight rows at a time",
                            ttStatus::TT_TODO_ACCESS_SHAPE
                        );
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    let rows = rows_of(unit_shape, at)?;
                    let cb = cb_id(plan.cb.get(&buffer).copied().ok_or_else(|| {
                        let _ = buffer;
                        ttStatus::TT_ERROR_BUFFER_NOT_PLACED
                    })?);
                    if lands_in_dst {
                        // An expand arrival consumed here: the unpack below reads
                        // the page this expand delivered, so this load waits for
                        // the unpacker's wake-up first, then counts itself done
                        // after. The reader's deposit for trip t+1 waits for this
                        // count, which is what keeps the leader's next send
                        // behind this unpack.
                        let arrival = expand_arrival.iter().position(|(c, _, _)| *c == cb).map(|pos| expand_arrival.remove(pos));
                        if arrival.is_none() && expanded_cbs.contains(&cb) {
                            eprintln!(
                                "libskamandros: {}: load {value} of expanded {cb:?} at loop depth {} found no expand arrival: every expand pairs with one load, so this load reads a page no expand delivered and emits no GOT wait or DONE count",
                                ttStatus::TT_INTERNAL_BUG,
                                loops.len()
                            );
                            return Err(ttStatus::TT_INTERNAL_BUG);
                        }
                        if let Some((_, site, nest)) = arrival.as_ref() {
                            let ops = arrival_wait_ops(k, *site, nest.len(), &compute_loop_at)?;
                            if nest.len() < compute_loop_at.len() {
                                let loop_id = compute_loop_at[nest.len()];
                                loop_waits.entry(loop_id).or_default().extend(ops.into_iter().map(|op| (Core::Unpack, op)));
                            } else {
                                for op in ops {
                                    m.push(Core::Unpack, op);
                                }
                            }
                        }
                        let mut scratch = Pool::new(&PAGE_POOL);
                        // The page this load names inside the cb's block: a reuse
                        // block keeps several pages live at once, so the unpacker
                        // cannot simply take the read pointer's page. It is
                        // tt-metal's `fifo_page_size * tile_index`, and the index
                        // may be a loop value.
                        let (page_offset, page_extra) = page_offset(&mut m, k, plan, param, &loops, Core::Unpack, buffer, offset, access, &mut scratch)?;
                        // A block is one unpack per tile: the pages after the
                        // first, each into its own `DstId` region. tt-metal reloads
                        // its partial band exactly this way (`load` a page of
                        // `interm0` per tile of the subblock).
                        // One page per tile of the access: a block reloads its
                        // `m * n` pages, a tile one, a narrow unit its own page.
                        // Each tile is the same sequence, so the block case is the
                        // tile case repeated.
                        let (bm, bn) = unit_shape.tiles();
                        let per_tile = unit_shape.elements() / (bm * bn);
                        let (_, _, page_bytes) = unit_of(page, dtype)?;
                        for t in 0..bm * bn {
                            let reg = regs[usize::from(t as u16)];
                            let (po, pe) = tile_page(page_offset, page_extra, t, page_bytes);
                            if wide && dtype == crate::dtype::DType::Bf16 {
                                widen_tile(&mut m, cb, dtype, per_tile, po, pe, reg)?;
                            } else {
                                unpack_tile(&mut m, cb, dtype, per_tile, po, pe, reg)?;
                            }
                        }
                        // An expand arrival consumed here: the unpack above ran,
                        // so count it done for the site's next trip. The reader's
                        // deposit for trip t+1 waits for this count, which is what
                        // keeps the leader's next send behind this unpack.
                        if let Some((_, site, _)) = arrival {
                            let mut words = Vec::new();
                            let sbase = site_base(&mut words, &mut scratch, site)?;
                            let done = scratch.take()?;
                            site_addr(&mut words, done, sbase, SITE_DONE)?;
                            incr_word(&mut words, &mut scratch, done)?;
                            scratch.give(done);
                            scratch.give(sbase);
                            for op in words {
                                m.push(Core::Unpack, op);
                            }
                        }
                    }
                    // A `matmul` operand's page is waited for and released by its
                    // own `wait`/`pop` ops.
                    let _ = rows;
                    let _ = offset;
                }
                Op::Store { src, buffer, offset, shape: access, add } => {
                    // An accumulator is written in place in `DstId`, not packed: the
                    // only form the verifier admits is a fill from a constant of
                    // the accumulator's own dtype, and the SFPU writes it row by
                    // row.
                    if k.is_acc(buffer) {
                        // `+=` is the packer adding into a cb page; an accumulator
                        // is written in `DstId` by the SFPU, which has no accumulate
                        // form here.
                        if add {
                            let _ = (at, src);
                            eprintln!(
                                "libskamandros: {}: store += into accumulator {buffer} does not exist: an accumulator is filled from a constant in DstId, not accumulated",
                                ttStatus::TT_TODO_ACC_STORE
                            );
                            return Err(ttStatus::TT_TODO_ACC_STORE);
                        }
                        // A narrow accumulator still fills a whole tile region; a
                        // block names its `m x n` tiles and is filled tile by tile.
                        let acc_shape = k.shape(buffer);
                        let wanted = match acc_shape {
                            RegShape::Block { .. } => acc_shape,
                            _ => RegShape::Tile,
                        };
                        if access_shape(access)? != wanted {
                            let _ = (at, access);
                            eprintln!(
                                "libskamandros: {}: store to accumulator {buffer} of {acc_shape:?} with access {access:?} does not name {wanted:?}",
                                ttStatus::TT_TODO_ACCESS_SHAPE
                            );
                            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                        }
                        let (bits, from) = match *k.at(src) {
                            Op::Const { bits, dtype, .. } => (bits, dtype),
                            _ => {
                                let _ = src;
                                eprintln!(
                                    "libskamandros: {}: store to accumulator {buffer} from {src}, which is {:?}, not a const",
                                    ttStatus::TT_TODO_ACC_STORE,
                                    k.at(src)
                                );
                                return Err(ttStatus::TT_TODO_ACC_STORE);
                            }
                        };
                        let acc_dtype = k.dtype(buffer);
                        if from != acc_dtype {
                            let _ = (from, acc_dtype);
                            eprintln!(
                                "libskamandros: {}: store to accumulator {buffer}: const {src} is {from:?}, but the accumulator is {acc_dtype:?}",
                                ttStatus::TT_TODO_ACC_STORE
                            );
                            return Err(ttStatus::TT_TODO_ACC_STORE);
                        }
                        // The lane is one 32-bit image: a bf16 element widens to it.
                        let bits = lane_image(from, bits);
                        let rows = rows_of(RegShape::Tile, at)?;
                        let regs = dst_regs(alloc, buffer)?;
                        // A clean accumulator section is one `ZEROACC` on the
                        // Matrix Unit, not a row sweep: tt-metal's math-side arm of
                        // the acquire/commit/release protocol
                        // (`_llk_math_clear_dest_section_`,
                        // `llk_math_common.h:117-136`) clears the whole `DstId` or
                        // the active 16-bit half, and the packer's arm
                        // (`_llk_pack_dest_section_done_`, `llk_pack_common.h:61-80`)
                        // does the same on release. `ZEROACC` only names the whole
                        // bank or an aligned half, so it is used when the fill's
                        // region is exactly one of those; any other region keeps
                        // the row-by-row `SFPSTORE` sweep, which is the
                        // `zeroacc_face_by_row` shape (`llk_math_eltwise_binary.h:356-376`).
                        // `reg_sync` places the wait for a packer that still reads
                        // the region, both arms alike.
                        let slots = u32::from(m.dst_slots());
                        let consecutive = regs.iter().enumerate().all(|(i, reg)| u32::from(*reg) == u32::from(regs[0]) + i as u32);
                        // No half-section form: `ZEROACC`'s half is selected by the
                        // hardware's dest-section parity, which flips at every
                        // section-done sync this program emits — the lowering does
                        // not track it, so a half fill can zero the wrong half and
                        // leave the accumulator's other half stale (measured:
                        // tile-path accumulation doubles every other launch).
                        // The sweep below names absolute rows.
                        // Full clear whenever the region is at least half the
                        // Dst: the half form's section is selected by hardware
                        // dest-section parity, which flips at sync points the
                        // lowering does not count, so it can zero the wrong half
                        // (measured: accumulation across launches on card).
                        let clear = if consecutive && regs.len() * 2 >= slots as usize {
                            Some(Op::ZeroaccAll { reg: regs[0] })
                        } else {
                            None
                        };
                        match clear {
                            Some(op) => m.push(Core::Math, op),
                            None => {
                                if m.dst_is_16_bit {
                                    // tt-metal's `zeroacc_face_by_row`
                                    // (`llk_math_eltwise_binary.h:363-381`, 16-bit
                                    // banks only): one ZEROACC(CLR_SPECIFIC) per
                                    // row under ADDR_MOD_1 (dest.incr = 0,
                                    // programmed here), DEST_TARGET at each
                                    // register in turn. The SFPSTORE sweep this
                                    // replaces used absolute Imm10 rows, which the
                                    // simulator models absolutely but silicon does
                                    // not (measured: multi-register fills left odd
                                    // registers stale on the card, exact in sim).
                                    m.push(
                                        Core::Math,
                                        thread_word(&[
                                            (thread::ADDR_MOD_DST_SEC1_DestIncr, 0u16),
                                            (thread::ADDR_MOD_DST_SEC1_DestCR, 0),
                                            (thread::ADDR_MOD_DST_SEC1_DestClear, 0),
                                        ])?,
                                    );
                                    for reg in regs {
                                        for row in (0..rows).step_by(16) {
                                            m.push(Core::Math, Op::ZeroaccSpecific { reg, row });
                                        }
                                    }
                                } else {
                                    // 32-bit banks keep the SFPSTORE sweep: tt-metal's
                                    // per-row clear is restricted to 16-bit banks
                                    // (`bank_is_16bit` gate above), and the sweep is
                                    // exact there (measured: f32 fills pass on card).
                                    m.push(Core::Math, Op::thread_word(DEST_TARGET_REG_CFG_MATH_OFFSET, 0));
                                    m.push(Core::Math, Op::lane_const(LRegId(0), bits));
                                    m.push(
                                        Core::Math,
                                        thread_word(&[
                                            (thread::ADDR_MOD_DST_SEC0_DestIncr, 0u16),
                                            (thread::ADDR_MOD_DST_SEC0_DestCR, 0),
                                            (thread::ADDR_MOD_DST_SEC0_DestClear, 0),
                                        ])?,
                                    );
                                    for reg in regs {
                                        for row in (0..rows).step_by(2) {
                                            m.push(Core::Math, Op::sfpstore(LRegId(0), reg, row, acc_dtype));
                                        }
                                    }
                                }
                            }
                        }
                        let _ = (offset, src);
                        // An accumulator store never reads a CB page, but a page
                        // this instruction was the last reader of is released here
                        // exactly like the packed path's.
                        break 'arm;
                    }
                    // `+=` is the packer's L1 accumulate: it adds the value in
                    // `DstId` into the page. Only an accumulator is a defined value
                    // for it; a store of anything else is an overwrite.
                    if add && !k.is_acc(src) {
                        let _ = at;
                        eprintln!(
                            "libskamandros: {}: store += from {src} ({:?}), which is not an accumulator; only the packer's accumulated store writes a DstId value into L1",
                            ttStatus::TT_TODO_ACC_STORE,
                            k.at(src)
                        );
                        return Err(ttStatus::TT_TODO_ACC_STORE);
                    }
                    let (dtype, page) = match cb_page_of(k, buffer) {
                        Some(pair) => pair,
                        None => {
                            eprintln!("libskamandros: {}: store buffer {buffer} is {:?}, not a cb", ttStatus::TT_ERROR_NOT_A_BUFFER, k.at(buffer));
                            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                        }
                    };
                    let unit_shape = access_shape(access)?;
                    // The page's shape is its layout, as on the load side.
                    // A block accumulator spills as its `m * n` pages: one pack
                    // per tile, the cb's circular-buffer operation stated by the buffer's `block`.
                    // tt-metal's `interm0`/`out_dfb` band is written the same way
                    // (`pack_tile` per tile of `out_subblock_num_tiles`).
                    // A cb's page is one unit; a block access names `m * n` of
                    // them, so a block stores into tile pages whatever the cb's
                    // own page shape.
                    let (bm, bn) = unit_shape.tiles();
                    let block = matches!(unit_shape, RegShape::Block { .. });
                    if unit_of(page, dtype)?.0 != unit_shape && !(block && unit_of(page, dtype)?.0 == RegShape::Tile) {
                        let _ = (at, access, page);
                        eprintln!(
                            "libskamandros: {}: store of {value} with access {access:?} ({unit_shape:?}) does not fit cb page {page:?} of {dtype:?}",
                            ttStatus::TT_TODO_ACCESS_SHAPE
                        );
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    // A column has no pack form yet: its 32 elements are one lane
                    // column of a tile, not a run the packer writes.
                    if unit_shape == RegShape::Column {
                        let _ = (at, access);
                        eprintln!("libskamandros: {}: store of {value} with column access {access:?} has no pack run", ttStatus::TT_TODO_ACCESS_SHAPE);
                        return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                    }
                    // A narrow value is packed as its own rows: the packer's
                    // `SETADCX` run is sixteen elements and the row mask names the
                    // two `DstId` rows the value occupies.
                    let rows = rows_of(unit_shape, at)?;
                    let cb = cb_id(plan.cb.get(&buffer).copied().ok_or_else(|| {
                        let _ = buffer;
                        ttStatus::TT_ERROR_BUFFER_NOT_PLACED
                    })?);
                    // The cb's `reserve`/`push` are the ops `add_movers` placed
                    // around this store. The `DstId` semaphore is `reg_sync`'s: the
                    // math thread has published the section and the packer reads it
                    // here.
                    // The page the store names inside the cb's block: the
                    // packer's base is the write pointer, and a block's pages are
                    // contiguous from it, exactly as the unpacker's read side is.
                    let mut scratch = Pool::new(&PAGE_POOL);
                    let (page_offset, page_extra) = page_offset(&mut m, k, plan, param, &loops, Core::Pack, buffer, offset, access, &mut scratch)?;
                    m.push(
                        Core::Pack,
                        Op::SetPackConfig {
                            dtype,
                            // A pack of a reduced accumulator carries the reduce's
                            // edge mask; every other pack keeps the whole tile.
                            mask: acc_mask[&owner(k, src)],
                            l1_acc: add,
                        },
                    );
                    // One page per tile of the access: `m * n` pages for a block,
                    // one for a tile or a narrow unit.
                    let regs = dst_regs(alloc, owner(k, src))?;
                    let (_, _, page_bytes) = unit_of(page, dtype)?;
                    if page_bytes % 16 != 0 {
                        return Err(ttStatus::TT_ERROR_BUFFER_OFFSET_OVERFLOW);
                    }
                    for t in 0..bm * bn {
                        let (po, pe) = tile_page(page_offset, page_extra, t, page_bytes);
                        m.push(Core::Pack, Op::set_pack_offset(regs[usize::from(t as u16)], 0));
                        // Every tile rewrites its destination absolutely, as
                        // tt-metal's `_llk_pack_` does (`program_packer_destination`
                        // per tile, `llk_pack.h:600`). The GPR `ADDDMAREG` walk
                        // raced the packer's destination latch on silicon
                        // (measured: odd tiles stale on the card, exact in sim,
                        // 2026-12-15). Quasar advances nothing here: its
                        // `PackRows` walk (`PACR0_TILE_INC`) moves the L1 tile.
                        match m.target {
                            Target::Quasar => {
                                if t == 0 {
                                    push_pack_base(&mut m, cb, po, pe)?;
                                }
                            }
                            Target::Blackhole => push_pack_base(&mut m, cb, po, pe)?,
                        }
                        m.push(Core::Pack, Op::PackRows { rows, last: true });
                    }
                }
                Op::Matmul { .. } | Op::Sum { .. }
                    if matches!(*op, Op::Matmul { .. }) || {
                        let acc = match *op {
                            Op::Sum { acc, .. } => acc,
                            _ => unreachable!(),
                        };
                        crate::dtype::ReduceDim::of(k.shape(acc)) == Some(crate::dtype::ReduceDim::Row)
                    } =>
                {
                    let operands: Vec<OpId> = match *op {
                        Op::Matmul { a, b, .. } => vec![a, b],
                        Op::Sum { x, s, .. } => vec![x, s],
                        _ => unreachable!(),
                    };
                    let mut cbs = Vec::new();
                    for v in operands {
                        if let Some(cb) = operand_cb(k, plan, v) {
                            cbs.push(cb);
                        }
                    }
                    for cb in cbs {
                        if let Some(pos) = expand_arrival.iter().position(|(c, _, _)| *c == cb) {
                            let (_, site, nest) = expand_arrival.remove(pos);
                            let ops = arrival_wait_ops(k, site, nest.len(), &compute_loop_at)?;
                            if nest.len() < compute_loop_at.len() {
                                let loop_id = compute_loop_at[nest.len()];
                                loop_waits.entry(loop_id).or_default().extend(ops.into_iter().map(|op| (Core::Unpack, op)));
                            } else {
                                for o in ops {
                                    m.push(Core::Unpack, o);
                                }
                            }
                            expand_done_owed.push((cb, site, nest));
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
    }
    for (loop_id, ops) in loop_waits {
        for (core, op) in ops {
            k.attach_after_virtual(loop_id, core, op);
        }
    }
    if let Some((cb, _, _)) = expand_arrival.first() {
        let _ = cb;
        eprintln!(
            "libskamandros: {}: an expand arrival on {cb:?} was never consumed by a load: the unpacker's done count for its site never runs, and the next trip's done wait would hang",
            ttStatus::TT_INTERNAL_BUG
        );
        return Err(ttStatus::TT_INTERNAL_BUG);
    }
    if let Some((cb, _, _)) = expand_done_owed.first() {
        let _ = cb;
        eprintln!("libskamandros: {}: an expand arrival on {cb:?} was never released by a pop: its DONE count never runs", ttStatus::TT_INTERNAL_BUG);
        return Err(ttStatus::TT_INTERNAL_BUG);
    }
    Ok(())
}

/// The cb a matrix-unit operand's page lives in, without emitting the page
/// address arithmetic that `fpu_page` produces.
pub(super) fn operand_cb(k: &Kernel, plan: &Plan, value: OpId) -> Option<CbId> {
    let id = owner(k, value);
    if let Some(Op::Load { buffer, .. }) = k.op(id) {
        return plan.cb.get(buffer).copied().map(cb_id);
    }
    if let Some(cb) = plan.scalar_page.get(&id).copied() {
        return Some(cb_id(cb));
    }
    plan.staged.get(&id).copied().map(cb_id)
}

/// The unpack-role arrival wait ops for one expand site. The caller decides
/// where in the program they land: in place for a consumer at the expand's
/// nest, or at the enclosing loop head for a consumer below it.
pub(super) fn arrival_wait_ops(k: &Kernel, site: usize, _nest: usize, _loop_at: &[OpId]) -> Result<Vec<Op>, ttStatus> {
    let _ = k;
    let mut ops: Vec<Op> = Vec::new();
    let mut scratch = Pool::new(&PAGE_POOL);
    let sbase = site_base(&mut ops, &mut scratch, site)?;
    let got = scratch.take()?;
    site_addr(&mut ops, got, sbase, SITE_GOT)?;
    let done = scratch.take()?;
    site_addr(&mut ops, done, sbase, SITE_DONE)?;
    let bound = scratch.take()?;
    let word = scratch.take()?;
    ops.push(Op::lw(bound, done, 0));
    let one = scratch.take()?;
    ops.push(Op::Li { reg: one, value: 1 });
    ops.push(Op::i_arith(IOp::Add, bound, bound, one));
    scratch.give(one);
    scratch.give(done);
    ops.push(Op::l1_poll_below(got, word, bound));
    scratch.give(word);
    scratch.give(bound);
    scratch.give(got);
    scratch.give(sbase);
    Ok(ops)
}
