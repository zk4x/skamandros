// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Unified program to machine IR: the only step from the SSA program to the
//! machine.
//!
//! `load` configures and fills the unpacker, the register ops become
//! load/op/store bodies on the math core, `store_to` configures and drains the
//! packer, and the `wait`/`reserve`/`push`/`pop` the mover pass inserted become
//! the cb operations. The cores run as a cb paced by semaphores: the packer
//! hands a `DstId` register back, the unpacker publishes each loaded unit, and
//! the math core publishes each stored one.
//!
//! Lowering runs the simplest possible allocation: one `DstId` per value, one
//! lane-register pair per value, one cb per buffer, and no hardware limit.
//! [`crate::passes::alloc::alloc`] is the pass that brings those inside the limits.

use std::collections::{BTreeMap, BTreeSet};

use crate::dtype::{BOp, UOp};
use crate::dtype::{DType, Dim, Extent, RegShape, Span, access_shape, unit_of};
use crate::kernel::{Bcast, BinarySfpOp, CbId, Core, DstId, ElwOp, IOp, LRegId, PackMask, Target, UnarySfpOp};
use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::riscv::reg;
use crate::status::ttStatus;
use tt_isa::cfg::blackhole::thread;

/// tt-metal's `semaphore::UNPACK_SYNC` (`ckernel_structs.h:20`): the unpacker
/// posts it when a config context is handed to the hardware and gets it once
/// the `MOP` is issued, so the RISC spin named by
/// [`crate::kernel::Op::SemPollBelow`] bounds the contexts in flight.
pub const SEM_UNPACK_SYNC: u8 = 5;
/// The semaphores the lowering itself uses and the semaphore pass must leave
/// alone: the unpacker's `UNPACK_SYNC`.
pub const FIXED_SEMS: [(u8, u8); 1] = [(SEM_UNPACK_SYNC, 0)];

/// The L1-word l1_semaphore: one 32-bit word per circular-buffer operation edge the Sync Unit cannot
/// hold, placed in the kernel's data arena by
/// [`crate::passes::alloc::plan_cbs`] and driven by the producer's `SW` and the
/// consumer's poll (`Op::L1Post`, `L1WaitFree`, `L1Wait`).
///
/// Eight, mirroring the Sync Unit's own `Semaphores[8]`: the l1_semaphore is the
/// overflow of one mechanism, so it is sized to the same number of edges.
/// tt-metal allocates at most sixteen *host L1* semaphore ids per core
/// (`tt_metal/impl/buffers/semaphore.hpp:15`), but this launch's message and
/// its dispatcher allocate none of them — the message carries programs,
/// arguments and the interface table (`firmware/src/dispatch.rs:88-165`), and
/// a completion is a Sync Unit semaphore — so the reserve here is zero.
// The l1_semaphore is one 4-byte word per carried circular-buffer operation entry. Eight words held
// every body that fit until the per-write `Math -> Unpack` reuse semaphores (one
// per unpack-written `DstId` a body packs) pushed the fused linear-attention body
// to nine; sixteen keeps the arena's own 4-byte granularity.
pub const L1_SEMS: u8 = 16;
/// Host L1 semaphore ids this launch already uses. None: see [`L1_SEMS`].
pub const L1_SEMS_RESERVED: u8 = 0;

/// `DstId` rows one 32x32 F32 tile occupies (`tt_isa`'s SFPU row is 16 elements).
pub const DST_ROWS: u32 = 64;
/// Elements in one 32x32 tile.
pub const TILE_ELEMENTS: u32 = 1024;
/// Elements in one 16x16 face: one `Src` unpack's run.
pub const FACE_ELEMENTS: u32 = TILE_ELEMENTS / 4;

/// The RISC-V registers a loop counts in, by nesting depth: the index counts up
/// from zero and the body may use it as a value. `encode` opens the loop with
/// the same pair, so `eval` and the branch agree on the index register.
///
/// The compute roles start with the caller-saved pair `t4`/`t5` and then `a7`/
/// `a1`; the movers start with (`a1`/`a2`, then `a3`/`a4`) because `t5` is
/// their NIU base. From the third level on both take the callee-saved bank,
/// which `encode` saves and restores around the program.
///
/// The compute roles' loop counters, innermost last: the out-block walk, the
/// k-block, the output subblock and `inner_dim`, as tt-metal's matmul body
/// nests them (`bmm_large_block_zm_fused_bias_activation_metal2.cpp:383-420`).
pub(crate) const COMPUTE_PAIRS: [(u8, u8); 7] = [
    (reg::T4, reg::T5),
    (reg::A7, reg::A1),
    (reg::S0, reg::S1),
    (reg::S2, reg::S3),
    (reg::S4, reg::S5),
    (reg::S6, reg::S7),
    (reg::S8, reg::S9),
];
/// The movers' loop counters, innermost last. tt-metal's reader nests the
/// out-block walk, the k-block, the operand row and the operand column
/// (`reader_bmm_tile_layout_in0_sender.cpp`), so a mover needs four pairs for
/// the same body. `s2`/`s3`/`s4` are its request temporaries ([`MOVER_POOL`]),
/// so the deeper levels take the bank above them.
pub(crate) const MOVER_PAIRS: [(u8, u8); 5] = [
    (reg::A1, reg::A2),
    (reg::A3, reg::A4),
    (reg::S0, reg::S1),
    (reg::S6, reg::S7),
    (reg::S8, reg::S9),
];

/// The index registers `eval` reads an induction value from, by depth.
const COMPUTE_INDEX: [u8; 7] = [
    COMPUTE_PAIRS[0].0,
    COMPUTE_PAIRS[1].0,
    COMPUTE_PAIRS[2].0,
    COMPUTE_PAIRS[3].0,
    COMPUTE_PAIRS[4].0,
    COMPUTE_PAIRS[5].0,
    COMPUTE_PAIRS[6].0,
];
const MOVER_INDEX: [u8; 5] = [MOVER_PAIRS[0].0, MOVER_PAIRS[1].0, MOVER_PAIRS[2].0, MOVER_PAIRS[3].0, MOVER_PAIRS[4].0];

/// Registers a role owns for evaluating a bound expression. They are disjoint
/// from `a0` (the launch arguments), `a6` (the CB interface), the loop counters
/// (`a1` is the second level's index) and the sync scratch `encode` uses.
const SCRATCH: [u8; 5] = [reg::A2, reg::A3, reg::A4, reg::A5, reg::T3];

/// A mover program's temporaries: everything it does not keep across ops. `t5`
/// is its NIU base, `t3` this tile's NOC word, `a0`/`a6` its arguments and CB
/// table, and `a1..a4`/`s0..s5` its loop counters, so those are not in the
/// pool; `a7` counts only on the compute roles. A copy's whole NoC request —
/// its addresses, its page pointer, its config words and its spin — allocates
/// from here too, and resolving a page through the launch's bank table is the
/// widest of those.
const MOVER_POOL: [u8; 10] = [reg::T6, reg::T4, reg::T0, reg::T1, reg::T2, reg::A5, reg::A7, reg::S2, reg::S3, reg::S4];

/// Registers a **compute** role's cb page offset is computed in, before the
/// encoder folds it into the base write.
///
/// `take` pops from the end, so the value lands on `A5` and the pointer
/// cancellation uses `A4`/`A3`/`A2`: `A2`..`A5` are the registers the encoder
/// never clobbers (`STAGE_POOL`), and none of them is a compute loop counter
/// (`COMPUTE_PAIRS`) or an induction register (`COMPUTE_INDEX`), so an index
/// over loop variables cannot clobber the register its own expression reads.
/// `s2` is `COMPUTE_INDEX[3]` and `(s2, s3)` is the depth-3 counter, which is
/// why this must not be a [`MOVER_POOL`]-filtered pool: that hands those out
/// first once `a5` is gone.
///
/// The `t` registers back a deeper cone. They are the encoder's own scratch
/// (`T0`/`T1`/`T2`/`T6`), which is safe here because a cone is plain RISC-V
/// with no circular-buffer operation encoding inside it; only the result register has to survive
/// the `Set{Pack,Unpack}Config`/`Base` words, and that is `A5`.
const PAGE_POOL: [u8; 8] = [reg::T0, reg::T1, reg::T2, reg::T6, reg::A2, reg::A3, reg::A4, reg::A5];

/// Registers the unpack role owns while publishing a computed scalar
/// (`stage_computed_scalar`). The value register is taken first and must
/// survive the CB circular-buffer operation encodings, which scratch `T0`/`T1`/`T2`/`T6`
/// (`encode.rs`); `A2`..`A5` are never clobbered, so the value takes the first
/// of them. The temporaries live only inside the cone evaluation (plain
/// RISC-V, no encoder scratch), so the encoder's scratch registers can back
/// the deeper cones. `take` pops from the end, so the value lands on `A2`.
const STAGE_POOL: [u8; 9] = [reg::T0, reg::T1, reg::T2, reg::T6, reg::T3, reg::A5, reg::A4, reg::A3, reg::A2];

/// The registers a role's index expressions may use, and the simplest allocator
/// there is: take one before evaluating an operand, give it back the moment the
/// op that consumes it is emitted. Its depth is the expression's nesting, not
/// its size, so a right-nested sum over nine values costs three registers rather
/// than nine. An empty pool is a compile error, never a silent reuse: there is
/// no spill slot, because a role's program has no frame.
struct Pool {
    free: Vec<u8>,
}

impl Pool {
    fn new(regs: &[u8]) -> Pool {
        Pool { free: regs.to_vec() }
    }

    /// A **mover** role's scratch: the given registers minus every mover loop
    /// counter.
    ///
    /// [`SCRATCH`] and [`STAGE_POOL`] are disjoint from the *compute* roles'
    /// pairs (`t4`/`t5`, `a7`/`a1`, then the callee-saved bank), but a mover
    /// counts in `a1`/`a2` and then `a3`/`a4` ([`MOVER_PAIRS`]) because `t5` is
    /// its NIU base. `a3` and `a4` are in both `SCRATCH` and `STAGE_POOL`, so a
    /// mover that resolved an index with either handed out its own depth-1
    /// induction register as a scratch: the loop counter was overwritten and
    /// every later trip — and every later read of the induction — computed with
    /// the wrong value. That is how a nested mover loop's page indices went
    /// wrong (the chunked scan's `gdn_chunk::scan_all_tiles`: all 768 output
    /// pages wrong, and right as soon as the inner page index was a constant).
    /// The invariant is by construction here, not by the caller remembering
    /// which table is disjoint from which.
    fn mover(regs: &[u8]) -> Pool {
        let counters: Vec<u8> = MOVER_PAIRS.iter().flat_map(|(index, limit)| [*index, *limit]).collect();
        Pool { free: regs.iter().copied().filter(|reg| !counters.contains(reg)).collect() }
    }

    fn take(&mut self) -> Result<u8, ttStatus> {
        self.free.pop().ok_or(ttStatus::TT_ERROR_REGISTERS_EXHAUSTED)
    }

    fn give(&mut self, reg: u8) {
        self.free.push(reg);
    }
}

/// The simplest allocation: a `DstId` register per value and a lane-register
/// pair per value, minted in program order with no reuse.
pub(super) struct Alloc {
    place: BTreeMap<OpId, DstId>,
    /// A block value's tiles, in row-major order. A tile value has none: its
    /// one home is `place`.
    block: BTreeMap<OpId, Vec<DstId>>,
    lreg: BTreeMap<OpId, (LRegId, LRegId)>,
}

impl Alloc {
    fn place_of(&self, value: OpId) -> Option<DstId> {
        self.place.get(&value).copied()
    }
}

/// Every `DstId` a value occupies: one for a tile, `m * n` for a block. Each has
/// its own liveness, so `alloc` can place them independently.
fn dst_regs(alloc: &Alloc, value: OpId) -> Result<Vec<DstId>, ttStatus> {
    if let Some(regs) = alloc.block.get(&value) {
        return Ok(regs.clone());
    }
    alloc.place_of(value).map(|reg| vec![reg]).ok_or_else(|| crate::status::internal_bug(format_args!("lower: value {value} has no `DstId`")))
}

/// The compiler's own cbs: a staging page for a computed value the Matrix Unit
/// reads. Placement is `plan_cbs`'s.
pub(super) struct Plan {
    /// The cb of every buffer the program declares, by value.
    cb: BTreeMap<OpId, CbId>,
    /// The staging page of each value the FPU reads that is not a `load`.
    staged: BTreeMap<OpId, CbId>,
    /// The page a scalar launch argument is splatted into for the datapath: a
    /// mover reads the argument word and writes it, and the unpacker stages the
    /// page in `DstId` for the lane path.
    scalar_page: BTreeMap<OpId, CbId>,
    /// The page a computed scalar is splatted into for the datapath: the
    /// unpacker evaluates the cone itself, once per trip of the publish loop,
    /// replicates the word across the page's first four rows, and stages it into
    /// the value's `DstId` home. One page per scalar; see
    /// [`scalar_stagable`] for what qualifies and `stage_computed_scalar` for
    /// the publish.
    staged_scalar: BTreeMap<OpId, CbId>,
    /// Where each staged scalar is published: the innermost loop enclosing
    /// all its lane uses, or `None` for a loop-invariant scalar published
    /// once at its definition. At most one trip body holds the write and
    /// every read, so their circular-buffer operation counts match by construction.
    staged_publish_at: BTreeMap<OpId, Option<OpId>>,
    /// The byte offset of each parameter's launch-argument block, in program
    /// order. See [`crate::passes::mover::arg_blocks`].
    arg_block: Vec<i32>,
    /// The site an `expand` owns, by its op id, in the order the sites were
    /// minted.
    expand: BTreeMap<OpId, usize>,
}

/// Whether `value` can be evaluated into a RISC-V register on the unpack role:
/// exactly the cone `eval`/`scalar_with` covers (loop inductions, launch
/// arguments, grid coordinates, integer and comparison arithmetic over them,
/// bool/i32 casts and selects). Anything else keeps the old refusal, which
/// names the missing lowering instead of staging half a value.
fn scalar_stagable(k: &Kernel, value: crate::kernel::OpId) -> bool {
    if k.shape(value) != RegShape::Scalar {
        return false;
    }
    match *k.at(value) {
        Op::Const { .. } | Op::Variable { .. } | Op::GridCoord { .. } => true,
        // The induction; the bound never evaluates.
        Op::VirtLoop { .. } => true,
        Op::Binary { op, a, b } => (op.returns_bool() || int_op(op).is_some()) && scalar_stagable(k, a) && scalar_stagable(k, b),
        Op::Cast { src, dtype } => {
            matches!((k.dtype(src), dtype), (DType::Bool, DType::Bool) | (DType::Bool, DType::I32) | (DType::I32, DType::Bool) | (DType::I32, DType::I32))
                && scalar_stagable(k, src)
        }
        Op::Select { cond, if_true, if_false } => scalar_stagable(k, cond) && scalar_stagable(k, if_true) && scalar_stagable(k, if_false),
        // A page-read f32 scalar (`load 1,1` of a reader-published row, the
        // packed fp8 gather's scale lane): the lane path reads it like a
        // staged computed scalar, and the unpacker evaluates the same form
        // per trip (`eval`'s `Load` arm reads the word out of L1, so the
        // offset cone must be stagable too). Anything else keeps the old
        // refusal, which names the missing lowering instead of staging
        // half a value.
        Op::Load { buffer, offset, .. } => k.dtype(value) == DType::F32 && matches!(*k.at(buffer), Op::CbId { .. }) && scalar_stagable(k, offset),
        _ => false,
    }
}

/// Mint the registers and cbs the lowering names: one `DstId` per value, one
/// lane-register pair per value, one cb per buffer, and the compiler's own
/// cbs (a reduce's 1.0 page, a staging page per computed `Src` operand).
///
/// Nothing here is limited by the hardware: the point of lowering with no reuse
/// is that a missing register is a `plan`-time error, not a silent overlay.
fn prepare(k: &Kernel, data_base: u32) -> Result<(Plan, Kernel, Alloc), ttStatus> {
    use crate::kernel::{Cb, Dst};
    let mut m = Kernel::default();
    let mut place: BTreeMap<OpId, DstId> = BTreeMap::new();
    let mut block: BTreeMap<OpId, Vec<DstId>> = BTreeMap::new();
    let mut lreg: BTreeMap<OpId, (LRegId, LRegId)> = BTreeMap::new();
    // The one `DstId` region every `fill` writes, minted on the first one.
    let mut fill_reg: Option<DstId> = None;
    // A scalar launch argument a datapath op reads (`%x = mul %tile %pos`)
    // is not index arithmetic: no mover can hand a lane a value, so the
    // compiler stages it in a page and in a `DstId` region of its own.
    let mut scalar_operands: BTreeSet<OpId> = BTreeSet::new();
    for (at, op) in k.ops() {
        let Op::Binary { a, b, .. } = *op else {
            continue;
        };
        if k.shape(at) == RegShape::Scalar {
            continue;
        }
        for v in [a, b] {
            if k.shape(v) == RegShape::Scalar && matches!(*k.at(v), Op::Variable { .. }) {
                scalar_operands.insert(v);
            }
        }
    }
    // A computed scalar a lane op reads (`%q = bitshiftright %w %sh` with
    // `%sh = mul %fld %c4`): neither a lane immediate nor a launch argument,
    // so the FPU-broadcast branch refuses it. The unpacker stages it instead
    // (see `stage_computed_scalar`), which needs exactly what `eval` covers.
    // Only what the FPU path refuses is diverted: a broadcast it can take
    // keeps its `Src` pages, bit for bit the old lowering.
    let mut staged_scalars: BTreeSet<OpId> = BTreeSet::new();
    // The lane ops reading each staged scalar: the publish must sit in a body
    // with all of them, or the write/read counts cannot balance (see
    // `staged_publish_at`). Maps the lane op to the scalar it reads.
    let mut staged_use_of: BTreeMap<OpId, OpId> = BTreeMap::new();
    for (at, op) in k.ops() {
        let Op::Binary { a, b, .. } = *op else {
            continue;
        };
        if k.shape(at) == RegShape::Scalar {
            continue;
        }
        if crate::dtype::broadcast_pair(k, op).is_some() {
            continue;
        }
        for v in [a, b] {
            let other = if v == a { b } else { a };
            if k.shape(v) != RegShape::Scalar {
                continue;
            }
            // The lane path walks one tile (or one row) per sweep.
            if !matches!(k.shape(other), RegShape::Tile | RegShape::Row) {
                continue;
            }
            if scalar_const(k, v).is_some() {
                continue;
            }
            if matches!(k.at(v), Op::Variable { .. }) {
                continue;
            }
            if scalar_stagable(k, v) {
                staged_scalars.insert(v);
                staged_use_of.insert(at, v);
            }
        }
    }
    // Where each staged scalar is published: the innermost loop enclosing all
    // its lane uses, so the write and every read run per trip of one body and
    // their circular-buffer operation counts match by construction. A write in an outer body
    // with reads in an inner one cannot balance (`reg_sync`'s Wrap count
    // refusal), and there is no post-hoist repair, so a scalar whose uses span
    // bodies publishes at its definition's own loop and keeps the refusal
    // rather than a wrong program. A scalar defined in the prologue is
    // loop-invariant and publishes once at its definition, like a launch
    // argument.
    let mut loop_stack: Vec<OpId> = Vec::new();
    let mut def_stack: BTreeMap<OpId, Vec<OpId>> = BTreeMap::new();
    let mut use_stacks: BTreeMap<OpId, Vec<Vec<OpId>>> = BTreeMap::new();
    for (at, op) in k.ops() {
        match *op {
            Op::VirtLoop { .. } => loop_stack.push(at),
            Op::VirtEndLoop => {
                loop_stack.pop();
            }
            _ => {}
        }
        if staged_scalars.contains(&at) {
            def_stack.insert(at, loop_stack.clone());
        }
        if let Some(v) = staged_use_of.get(&at).copied() {
            use_stacks.entry(v).or_default().push(loop_stack.clone());
        }
    }
    let mut staged_publish_at: BTreeMap<OpId, Option<OpId>> = BTreeMap::new();
    for v in &staged_scalars {
        let def = def_stack.get(v).cloned().unwrap_or_default();
        // Longest common prefix of the use stacks: the bodies enclosing every
        // lane use, outermost first.
        let mut common: Vec<OpId> = Vec::new();
        if let Some(stacks) = use_stacks.get(v) {
            for (i, stack) in stacks.iter().enumerate() {
                if i == 0 {
                    common = stack.clone();
                } else {
                    let n = common.iter().zip(stack.iter()).take_while(|(a, b)| a == b).count();
                    common.truncate(n);
                }
            }
        }
        let publish = if def.is_empty() {
            // Prologue: once at the definition.
            None
        } else if common.len() >= def.len() && common[..def.len()] == def[..] {
            // The innermost common body, at or below the definition.
            common.last().copied()
        } else {
            // The uses span bodies outside the definition's loop: the
            // definition's own loop, which may refuse downstream.
            def.last().copied()
        };
        staged_publish_at.insert(*v, publish);
    }
    for (id, op) in k.ops() {
        let homes = matches!(
            *op,
            Op::Acc { .. }
                | Op::Variable { .. }
                | Op::Load { .. }
                | Op::Cast { .. }
                | Op::Unary { .. }
                | Op::Binary { .. }
                | Op::Select { .. }
                | Op::Transpose { .. }
                | Op::FillCb { .. }
        );
        if !homes {
            continue;
        }
        // A type-level `tf32` cast names the source's register: it has no
        // `DstId` region and no lane of its own.
        if let Op::Cast { src, dtype } = *op
            && crate::dtype::tf32_cast_is_alias(k.dtype(src), dtype)
        {
            continue;
        }
        // A scalar is index arithmetic (it names a shape term), not a datapath
        // value: the movers evaluate it in RISC-V and it is packed nowhere. An
        // `acc` is the exception: a `1,1` acc still folds in a whole `DstId` tile
        // region and is packed from it. A computed scalar feeding a lane op is
        // the other exception: the unpacker stages it in `DstId` per trip.
        if k.shape(id) == RegShape::Scalar
            && !scalar_operands.contains(&id)
            && !staged_scalars.contains(&id)
            && !matches!(*op, Op::Acc { .. } | Op::FillCb { .. })
        {
            continue;
        }
        let dtype = k.dtype(id);
        // A `fill` writes a page from a constant and never overlaps another
        // fill (the packer drains one page before the next fill's rows, in
        // program order), so every fill shares one `DstId` region. Giving each
        // its own would pin one slot per fill for the whole kernel: the
        // allocator's live ranges are positions in the role-grouped op list, so
        // the packer's read at the end makes the region look live throughout.
        if matches!(*op, Op::FillCb { .. }) {
            let reg = match fill_reg {
                Some(reg) => reg,
                None => {
                    let reg = m.dsts.push(Dst { dtype, shape: [32, 32], section: 0 });
                    fill_reg = Some(reg);
                    reg
                }
            };
            place.insert(id, reg);
            while usize::from(m.lregs.len()) < usize::from(crate::passes::alloc::LREGS) {
                m.lregs.push(crate::kernel::LReg { dtype, index: 0 });
            }
            lreg.insert(id, (LRegId(0), LRegId(1)));
            continue;
        }
        // A block is `m * n` tile regions, each with its own liveness.
        let (tm, tn) = k.shape(id).tiles();
        let count = (tm * tn) as usize;
        let mut regs: Vec<DstId> = Vec::with_capacity(count);
        for _ in 0..count {
            regs.push(m.dsts.push(Dst { dtype, shape: [32, 32], section: 0 }));
        }
        place.insert(id, regs[0]);
        if count > 1 {
            block.insert(id, regs);
        }
        // A body's lanes are the hardware's own: lane 0 is the input and lane 1
        // the output of every row body, with 2..7 as the scratch the bodies
        // name (an `exp2` or a reciprocal needs all six).
        while usize::from(m.lregs.len()) < usize::from(crate::passes::alloc::LREGS) {
            m.lregs.push(crate::kernel::LReg { dtype, index: 0 });
        }
        lreg.insert(id, (LRegId(0), LRegId(1)));
    }
    // The block values' `DstId` sections are marked after `lower_with`'s
    // operand walk has decided which of them enter `DstId` at all.
    // One element width for the whole bank: a value that needs more than 16 bits
    // forces 32-bit mode, which tt-metal calls `DST_ACCUM_MODE`. A `tf32` value
    // is a 32-bit `f32` in `DstId`, so it counts as wide.
    let wide = place.keys().any(|v| matches!(k.dtype(*v), DType::F32 | DType::Tf32 | DType::I32));
    m.dst_is_16_bit = !wide;

    let mut plan = Plan {
        cb: BTreeMap::new(),
        staged: BTreeMap::new(),
        scalar_page: BTreeMap::new(),
        staged_scalar: BTreeMap::new(),
        staged_publish_at,
        arg_block: Vec::new(),
        expand: BTreeMap::new(),
    };
    for (id, op) in k.ops() {
        if let Op::CbId { dtype, page, len, .. } = *op {
            let cb = m.cbs.push(Cb::unplaced(dtype, page, len));
            plan.cb.insert(id, cb);
        }
    }
    // A `max` reduce's `SrcB` row of 1.0 is the program's: the parser mints the
    // page and its `fill`, so it is an `Op::CbId` of the kernel like every other
    // and `prepare` has nothing to add.
    // The staging page of every value the FPU reads that is not a `load`: the
    // Matrix Unit's `Src` banks are filled from L1, so a computed value is
    // packed into a page the compiler owns. The lowering writes and consumes
    // that page at one consumer (it packs just before the FPU reads it and pops
    // just after), so two values of the same dtype can share a page whenever
    // their consumer ranges do not overlap. The interface table is 64 entries
    // and a block of consecutive nibble pages reaches it: with a page per value
    // the unrolled block mints a page per page of the block, and the count, not
    // L1, is what runs out.
    let mut uses: BTreeMap<OpId, (OpId, OpId)> = BTreeMap::new();
    for (at, op) in k.ops() {
        for operand in page_operands(k, op) {
            let value = owner(k, operand);
            if matches!(k.at(value), Op::Load { .. }) {
                continue;
            }
            // A scalar launch argument is not packed from `DstId`: the mover
            // fills its page from the argument word (`lower_scalar_page`).
            if scalar_operands.contains(&value) {
                continue;
            }
            // A computed scalar feeding a lane op is not packed from `DstId`
            // either: the unpacker stages its own page per trip
            // (`stage_computed_scalar`).
            if staged_scalars.contains(&value) || staged_scalars.contains(&operand) {
                continue;
            }
            uses.entry(value).and_modify(|(_, last)| *last = at).or_insert((at, at));
        }
    }
    // First use is the program order the page is handed out in; a value's last
    // use is when the page becomes free again. Values whose first use is the
    // same op overlap (a `matmul` reads two staged operands at once) and take
    // different pages.
    let mut ordered: Vec<(OpId, OpId, OpId)> = uses.iter().map(|(&value, &(first, last))| (first, last, value)).collect();
    ordered.sort_by_key(|(first, _, _)| *first);
    let mut active: Vec<(DType, CbId, OpId)> = Vec::new();
    let mut idle: Vec<(DType, CbId)> = Vec::new();
    for (first, last, value) in ordered {
        let dtype = k.dtype(value);
        let mut i = 0;
        while i < active.len() {
            if active[i].2 < first {
                let (dtype, cb, _) = active.remove(i);
                idle.push((dtype, cb));
            } else {
                i += 1;
            }
        }
        let cb = match idle.iter().position(|(free, _)| *free == dtype) {
            Some(i) => idle.swap_remove(i).1,
            None => m.cbs.push(Cb::unplaced(dtype, [32, 32], 1)),
        };
        active.push((dtype, cb, last));
        plan.staged.insert(value, cb);
    }
    // A datapath scalar's page: the mover writes the argument word into every
    // element (the SFPU lane read takes a row; the FPU's `SrcB` broadcast reads
    // face 0's first element), and the unpacker stages it in `DstId` once.
    for (id, _) in k.ops() {
        if !scalar_operands.contains(&id) {
            continue;
        }
        let dtype = k.dtype(id);
        let cb = m.cbs.push(Cb::unplaced(dtype, [32, 32], 1));
        plan.scalar_page.insert(id, cb);
    }
    // A computed scalar's page: the unpacker writes the word itself, once per
    // trip of the publish loop, and stages the first four rows in `DstId`. One
    // page per scalar: sharing would need liveness across trip loops for
    // 4 KiB.
    for id in &staged_scalars {
        let dtype = k.dtype(*id);
        let cb = m.cbs.push(Cb::unplaced(dtype, [32, 32], 1));
        plan.staged_scalar.insert(*id, cb);
    }
    // One site per `expand` (and per `expand_pull`, which keeps the
    // arrival-flag multicast and the credit protocol): the words its
    // leaders and receivers share. Nothing is detected — a copy the
    // program wrote local stays local, and only an `expand` fans out
    // ("One lowering per op").
    for (at, op) in k.ops() {
        if matches!(op, Op::Expand { .. } | Op::ExpandPull { .. }) {
            plan.expand.insert(at, plan.expand.len());
        }
    }
    m.mcast = vec![crate::kernel::McastSite::default(); plan.expand.len()];
    let launch_params = crate::compile::parameter_kinds(k);
    plan.arg_block = crate::passes::mover::arg_blocks(&launch_params);
    // The cbs are placed *before* the walk: a mover that names a page's L1
    // address (a copy whose index is read out of a page) needs it here, and the
    // cb set is already final — the program's cbs, the ones page and the
    // staging pages are all minted above.
    m.plan_cbs(data_base)?;
    Ok((plan, m, Alloc { place, block, lreg }))
}

/// The values one op reads from an L1 page because its `Src` banks are filled
/// by the unpacker: a `matmul`'s two operands, a reduce's operand and scaler,
/// and the two operands of an FPU broadcast.
fn page_operands(k: &Kernel, op: &Op) -> Vec<OpId> {
    if let Some((tile, narrow)) = crate::dtype::broadcast_pair(k, op) {
        // A scalar *constant* narrow is the binary lane op's immediate
        // (`scalar_const`), not a page: the datapath reads it as a word, and
        // the tile beside it takes the lane path through `DstId`. Neither is a
        // `Src` page, so neither is staged here (the CB would be minted and
        // never read).
        let immediate = k.shape(narrow) == RegShape::Scalar && scalar_const(k, narrow).is_some();
        if immediate {
            return Vec::new();
        }
        return vec![tile, narrow];
    }
    match *op {
        Op::Matmul { a, b, .. } => vec![a, b],
        Op::Sum { x, s, .. } => vec![x, s],
        Op::Max { x, s, .. } => vec![x, s],
        Op::Transpose { src } => vec![src],
        _ => Vec::new(),
    }
}

/// The value a bitcast chain ends at: a bitcast has no home of its own.
fn owner(k: &Kernel, value: OpId) -> OpId {
    let mut at = value;
    loop {
        match *k.at(at) {
            Op::Bitcast { src, .. } => at = src,
            // `cast x to tf32` and `cast tf32 to f32` are type-level: the
            // value stays in the source's register, so its consumers own the
            // same `DstId` region.
            Op::Cast { src, dtype } if crate::dtype::tf32_cast_is_alias(k.dtype(src), dtype) => {
                at = src;
            }
            // An elementwise `max`/`min` against an accumulator writes back
            // into it: tt-metal's `binary_max_tile` overwrites `reduce_dst_idx`
            // (`compute_common.hpp:255-303`), so the value's home is the
            // accumulator's `DstId` tile.
            Op::Binary { op: BOp::Max | BOp::Min, a, b } if k.is_acc(a) || k.is_acc(b) => {
                let acc = if k.is_acc(a) { a } else { b };
                if acc == at {
                    return at;
                }
                at = acc;
            }
            _ => return at,
        }
    }
}

impl Kernel {
    /// Lower for `target` over an arena starting at `data_base`: the staged
    /// lowering passes run in order, only the kernel persists between them.
    pub fn lower_at_for(&mut self, data_base: u32, target: Target) -> Result<(), ttStatus> {
        self.target = target;
        let (rewritten, strips) = match target {
            Target::Blackhole => match u32::try_from(crate::runtime::dram_channels().len()).ok().filter(|banks| *banks > 0) {
                Some(banks) => strip_blocks(self, banks)?,
                None => (None, Strips::default()),
            },
            Target::Quasar => (None, Strips::default()),
        };
        if let Some(rewritten) = rewritten {
            *self = rewritten;
        }
        let a = analyze(self, data_base, target)?;
        let vk = self.clone();
        install_metadata(self, &a.base);

        let mut loops: Vec<OpId> = Vec::new();
        let mut mover: Option<Core> = Some(Core::Reader);
        let mut expand_arrival: Vec<(CbId, usize, Vec<OpId>)> = Vec::new();
        let mut expand_done_owed: Vec<(CbId, usize, Vec<OpId>)> = Vec::new();
        let mut later_writes = a.later_writes.clone();
        let mut loop_waits: BTreeMap<OpId, Vec<(Core, Op)>> = BTreeMap::new();
        let sfpu_acc_mask = a.acc_mask.clone();
        let mut fpu_acc_mask = a.acc_mask.clone();
        let mut matmul_prelude: Vec<(Core, Op)> = Vec::new();
        let mut loop_stack: Vec<loops::Open> = Vec::new();
        let mut loop_opens: BTreeMap<OpId, OpId> = BTreeMap::new();

        let mut cur = self.head;
        while !cur.is_null() {
            let next = self.ops[cur].next;
            let op = self.at(cur).clone();
            match op {
                Op::EndReader => {
                    mover = None;
                    cur = next;
                    continue;
                }
                Op::EndCompute => {
                    mover = Some(Core::Writer);
                    cur = next;
                    continue;
                }
                _ => {}
            }
            let saved_tail = self.tail;
            if !next.is_null() {
                self.ops[cur].next = OpId::NULL;
                self.tail = cur;
            }
            if matches!(op, Op::VirtLoop { .. }) {
                let before = self.ops[cur].prev;
                loops::lower_one(&vk, self, &a, cur, &op, &loops, mover, &mut loop_stack)?;
                let first = if before.is_null() { self.head } else { self.ops[before].next };
                loop_opens.insert(cur, first);
                loops.push(cur);
            } else if matches!(op, Op::VirtEndLoop) {
                loops::lower_one(&vk, self, &a, cur, &op, &loops, mover, &mut loop_stack)?;
                loops.pop();
            } else {
                loops::lower_one(&vk, self, &a, cur, &op, &loops, mover, &mut loop_stack)?;
            }
            effects::lower_one(
                &vk,
                self,
                &a,
                &strips,
                cur,
                &op,
                &loops,
                mover,
                &mut expand_arrival,
                &mut expand_done_owed,
                &mut later_writes,
                &mut loop_waits,
            )?;
            sfpu::lower_one(&vk, self, &a, cur, &op, &loops, &sfpu_acc_mask)?;
            fpu::lower_one(&vk, self, &a, cur, &op, &loops, &mut fpu_acc_mask, &mut matmul_prelude)?;
            scalar::lower_one(&vk, self, &a, cur, &op, &loops, mover)?;
            if !next.is_null() {
                let new_tail = self.tail;
                self.ops[new_tail].next = next;
                self.ops[next].prev = new_tail;
                self.tail = saved_tail;
            }
            cur = next;
        }
        for (loop_id, ops) in loop_waits {
            let before = loop_opens.get(&loop_id).copied().unwrap_or(loop_id);
            for (core, op) in ops {
                self.insert_op_before(before, core, op);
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
        for (core, op) in matmul_prelude.into_iter().rev() {
            self.prepend_machine(core, op);
        }
        self.lower_setup()?;
        self.lower_cleanup();
        Ok(())
    }
}

// ---- staged lowering pipeline ----

pub(super) mod effects;
pub(super) mod fpu;
pub(super) mod loops;
pub(super) mod scalar;
pub(super) mod sfpu;

pub(crate) use effects::param_pages;
use effects::{Strip, Strips, param_elements, strip_run, strip_slot};
use sfpu::{int_op, scalar_const};

/// Program-local analysis recomputed from the live kernel inside each pass;
/// nothing here survives past the pass that computed it.
pub(super) struct Analysis {
    pub(super) plan: Plan,
    pub(super) base: Kernel,
    pub(super) alloc: Alloc,
    pub(super) param: BTreeMap<OpId, u32>,
    pub(super) wide: bool,
    pub(super) acc_mask: BTreeMap<OpId, PackMask>,
    pub(super) matmul_use: BTreeSet<OpId>,
    pub(super) non_matmul_use: BTreeSet<OpId>,
    pub(super) other_use: BTreeSet<OpId>,
    pub(super) packer_fill: BTreeSet<usize>,
    pub(super) expanded_cbs: BTreeSet<CbId>,
    pub(super) push_sites: BTreeMap<OpId, Vec<usize>>,
    pub(super) later_writes: BTreeSet<(CbId, u32)>,
}

pub(super) fn analyze(k: &Kernel, data_base: u32, target: Target) -> Result<Analysis, ttStatus> {
    let (plan, mut base, alloc) = prepare(k, data_base)?;
    base.target = target;
    let wide = !base.dst_is_16_bit;
    let mut param: BTreeMap<OpId, u32> = BTreeMap::new();
    let mut next = 0u32;
    for (id, op) in k.ops() {
        if matches!(op, Op::Param { .. } | Op::Variable { .. }) {
            param.insert(id, next);
            next += 1;
        }
    }
    let acc_mask: BTreeMap<OpId, PackMask> = k
        .ops()
        .map(|(id, _)| {
            let mask = match k.shape(id) {
                RegShape::Row => PackMask::Col,
                RegShape::Column => PackMask::Row,
                _ => PackMask::None,
            };
            (id, mask)
        })
        .collect();
    let mut matmul_use: BTreeSet<OpId> = BTreeSet::new();
    let mut non_matmul_use: BTreeSet<OpId> = BTreeSet::new();
    let mut other_use: BTreeSet<OpId> = BTreeSet::new();
    for (at, op) in k.ops() {
        let transparent = match *op {
            Op::Cast { src, dtype } => crate::dtype::tf32_cast_is_alias(k.dtype(src), dtype),
            _ => false,
        };
        for v in op.parameters() {
            if transparent {
                continue;
            }
            let home = owner(k, v);
            if matches!(*op, Op::Copy { dst, src, .. } if v != dst && v != src) {
                continue;
            }
            other_use.insert(home);
            if let Some((tile, narrow)) = crate::dtype::broadcast_pair(k, op)
                && (v == tile || v == narrow)
            {
                let immediate = k.shape(narrow) == RegShape::Scalar
                    && (scalar_const(k, narrow).is_some() || plan.scalar_page.contains_key(&narrow) || plan.staged_scalar.contains_key(&narrow));
                if !immediate {
                    matmul_use.insert(home);
                    continue;
                }
            }
            match *op {
                Op::Matmul { a, b, .. } if v == a || v == b => {
                    matmul_use.insert(home);
                }
                Op::Sum { x, s, .. } if v == x || v == s => {
                    matmul_use.insert(home);
                }
                Op::Max { x, s, .. } if v == x || v == s => {
                    matmul_use.insert(home);
                }
                Op::Transpose { src } if v == src => {
                    matmul_use.insert(home);
                }
                _ => {
                    non_matmul_use.insert(home);
                }
            }
            let _ = at;
        }
    }
    let mut section = 0u32;
    for (value, regs) in &alloc.block {
        let value = *value;
        let included = match *k.at(value) {
            Op::Load { into, .. } => into.is_none() && (non_matmul_use.contains(&value) || !matmul_use.contains(&value)),
            _ => true,
        };
        if !included {
            continue;
        }
        section += 1;
        for reg in regs {
            base.dsts[*reg].section = section;
        }
    }
    let mut later_writes: BTreeSet<(CbId, u32)> = BTreeSet::new();
    {
        let mut since_push: BTreeMap<CbId, BTreeSet<u32>> = BTreeMap::new();
        let mut cur = k.tail;
        while !cur.is_null() {
            let op = k.at(cur);
            match *op {
                Op::Push { cb, .. } => {
                    if let Some(cb) = plan.cb.get(&cb) {
                        since_push.remove(cb);
                    }
                }
                Op::Copy { dst, dst_offset, .. } => {
                    if let (Op::CbId { dtype, page, .. }, Some(cb)) = (k.at(dst), plan.cb.get(&dst)) {
                        let (_, _, page_bytes) = crate::dtype::unit_of(*page, *dtype)?;
                        let offset = k.const_i32(dst_offset).unwrap_or(0);
                        let page = if offset > 0 {
                            u32::try_from(offset).ok().and_then(|n| n.checked_mul(page_bytes)).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
                        } else {
                            0
                        };
                        if !since_push.entry(*cb).or_default().insert(page) {
                            later_writes.insert((*cb, page));
                        }
                    }
                }
                _ => {}
            }
            cur = k.ops[cur].prev;
        }
    }
    let push_sites = effects::pair_expand_pushes(k, &plan.cb, &plan.expand);
    let mut packer_fill: BTreeSet<usize> = BTreeSet::new();
    {
        let mut in_reader = true;
        let mut reader_ids: BTreeSet<OpId> = BTreeSet::new();
        for (id, op) in k.ops() {
            if matches!(op, Op::EndReader) {
                in_reader = false;
            } else if in_reader {
                reader_ids.insert(id);
            }
        }
        for (push, sites) in &push_sites {
            if !reader_ids.contains(push) {
                packer_fill.extend(sites.iter().copied());
            }
        }
    }
    let mut expanded_cbs: BTreeSet<CbId> = BTreeSet::new();
    for (_, op) in k.ops() {
        if let Op::Expand { src, .. } | Op::ExpandPull { src, .. } = op {
            if let Some(c) = plan.cb.get(src) {
                expanded_cbs.insert(*c);
            }
        }
    }
    Ok(Analysis { plan, base, alloc, param, wide, acc_mask, matmul_use, non_matmul_use, other_use, packer_fill, expanded_cbs, push_sites, later_writes })
}

/// Copy the machine metadata (cbs/dsts/lregs/mcast/width) prepared by a pass's
/// local analysis into the live kernel, once, on the first lowering pass.
pub(super) fn install_metadata(k: &mut Kernel, base: &Kernel) {
    k.cbs = base.cbs.clone();
    k.dsts = base.dsts.clone();
    k.lregs = base.lregs.clone();
    k.mcast = base.mcast.clone();
    k.dst_is_16_bit = base.dst_is_16_bit;
    k.l1_sem_base = base.l1_sem_base;
    k.l1_sem_count = base.l1_sem_count;
    k.l1_sem_init = base.l1_sem_init.clone();
    k.sems = base.sems.clone();
}

impl Kernel {
    /// Insert a machine op at the absolute head, before every current op.
    pub(super) fn prepend_machine(&mut self, core: Core, op: Op) {
        if self.head.is_null() {
            self.push(core, op);
        } else {
            let head = self.head;
            self.insert_op_before(head, core, op);
        }
    }
}

/// Every `copy`/`load` page index on a tensor parameter must lie inside the
/// parameter's pages. The declaration is the element count the program wrote,
/// and the host allocates it in tile pages ([`param_pages`], tt-metal's
/// `ttMemAlloc` page); an index that reaches past the last page makes the mover
/// read whatever follows the parameter in DRAM.
///
/// The index folds when it is a constant, a constant expression, or an
/// expression over a loop induction whose trip count is known: the induction
/// runs `0..trips`, so the bound is the trip count times its step. A bound that
/// does not fold is left to the runtime and counted, never guessed.
impl Kernel {
    /// Check every parameter page index.
    pub fn check_param_pages(&self) -> Result<(), ttStatus> {
        check_param_pages_of(self)
    }
}

pub(super) fn check_param_pages_of(k: &Kernel) -> Result<(), ttStatus> {
    /// An interval, and whether it is the expression's exact reachable set.
    ///
    /// A refusal needs `exact`. An over-approximation whose end crosses the
    /// parameter's last page would refuse a program that never leaves it, and a
    /// false refusal is a broken gate. The measured case is the band prologue:
    /// `start` and `per` are each exact but their *sum* is not, because the
    /// site with the larger `per` has the smaller `start`. An
    /// inexact over-reach is counted with the unbounded indices — the check
    /// skips what it cannot decide
    #[derive(Clone, Copy)]
    struct Iv {
        lo: i64,
        hi: i64,
        exact: bool,
    }

    impl Iv {
        fn point(v: i64) -> Iv {
            Iv { lo: v, hi: v, exact: true }
        }

        fn is_point(&self) -> bool {
            self.lo == self.hi
        }

        fn union(self, other: Iv) -> Iv {
            Iv { lo: self.lo.min(other.lo), hi: self.hi.max(other.hi), exact: self.exact && other.exact }
        }
    }

    /// The bound analysis for one access: the program, the loop inductions
    /// already known, the grid extents, and the guard conditions of the loops
    /// the access sits inside (`%ih = loop %ishead` means `item < heads` holds
    /// in the body).
    struct Ctx<'a> {
        k: &'a Kernel,
        induction: &'a BTreeMap<OpId, Iv>,
        grid: Option<(i64, i64)>,
        /// `(a <op> b)` that holds at this point, from the enclosing guard
        /// loops, innermost last.
        guards: Vec<(BOp, OpId, OpId)>,
    }

    impl Ctx<'_> {
        /// The interval, narrowed by the guard conditions that name the value.
        fn bounds(&self, value: OpId) -> Option<Iv> {
            self.bounds_at(value, 0)
        }

        fn bounds_at(&self, value: OpId, depth: usize) -> Option<Iv> {
            if depth > 256 {
                // A bound analysis that recurses for ever is a defect, not a
                // bound: stop and leave the index unverified.
                if crate::passes::debug::debug_at(crate::passes::debug::DEBUG_EVENTS) {
                    eprintln!("libskamandros: bound analysis recursed past 256 levels at {value}; the page index is left unverified");
                }
                return None;
            }
            let raw = self.raw(value, depth)?;
            let mut out = raw;
            for &(op, a, b) in &self.guards {
                let (other_is_a, other) = if value == a {
                    (false, b)
                } else if value == b {
                    (true, a)
                } else {
                    continue;
                };
                let Some(other) = self.raw(other, depth + 1) else {
                    continue;
                };
                match (op, other_is_a) {
                    (BOp::Cmplt, false) => out.hi = out.hi.min(other.hi - 1),
                    (BOp::Cmplt, true) => out.lo = out.lo.max(other.lo + 1),
                    (BOp::Cmpgt, false) => out.lo = out.lo.max(other.lo + 1),
                    (BOp::Cmpgt, true) => out.hi = out.hi.min(other.hi - 1),
                    (BOp::Cmpge, false) => out.lo = out.lo.max(other.lo),
                    (BOp::Cmpge, true) => out.hi = out.hi.min(other.hi),
                    (BOp::Eq, _) => {
                        out.lo = out.lo.max(other.lo);
                        out.hi = out.hi.min(other.hi);
                    }
                    _ => {}
                }
            }
            Some(out)
        }

        fn raw(&self, value: OpId, depth: usize) -> Option<Iv> {
            match *self.k.at(value) {
                Op::Const { dtype: DType::I32, bits } => Some(Iv::point(i64::from(bits as i32))),
                Op::VirtLoop { .. } => self.induction.get(&value).copied(),
                // A tile's coordinate is in `0..extent-1` when the program's
                // `grid` line is constant, which is every band kernel this
                // library emits: a page base of the form `%site * pages` is
                // bounded, not unknown. Without this a band program's every
                // page index was left unverified and counted.
                Op::GridCoord { axis } => {
                    let (gx, gy) = self.grid?;
                    let extent = if axis == 0 { gx } else { gy };
                    Some(Iv { lo: 0, hi: extent - 1, exact: true })
                }
                // A comparison's value is a boolean word.
                Op::Binary { op: BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq | BOp::And | BOp::Or, .. } => {
                    Some(Iv { lo: 0, hi: 1, exact: self.truth(value) == Some(true) || self.truth(value) == Some(false) })
                }
                // A select is one of its arms: their union, and when the
                // condition's truth follows from the arms' intervals (the band
                // prologue's `sel(site < rem, site, rem)` with `rem` a
                // constant) it is just the arm taken.
                Op::Select { cond, if_true, if_false } => match self.truth(cond) {
                    Some(true) => self.bounds_at(if_true, depth + 1),
                    Some(false) => self.bounds_at(if_false, depth + 1),
                    None => {
                        // Each arm also uses the condition when the arm *is*
                        // one of the compared values: `sel(a < b, a, b)` has
                        // `a <= b - 1` in its true arm even when `a` alone is
                        // unbounded.
                        let ti = self.bounds_at(if_true, depth + 1)?;
                        let fi = self.bounds_at(if_false, depth + 1)?;
                        let (t0, t1) = self.refine(cond, if_true, true, (ti.lo, ti.hi));
                        let (f0, f1) = self.refine(cond, if_false, false, (fi.lo, fi.hi));
                        let mut out = ti.union(fi);
                        out.lo = t0.min(f0);
                        out.hi = t1.max(f1);
                        // The two arms are reached at different sites, so the
                        // union is the value's own range but says nothing about
                        // the sum it appears in.
                        out.exact = false;
                        Some(out)
                    }
                },
                Op::Binary { op, a, b } => {
                    let a = self.bounds_at(a, depth + 1)?;
                    let b = self.bounds_at(b, depth + 1)?;
                    match op {
                        BOp::Add => {
                            Some(Iv { lo: a.lo.checked_add(b.lo)?, hi: a.hi.checked_add(b.hi)?, exact: a.exact && b.exact && (a.is_point() || b.is_point()) })
                        }
                        BOp::Sub => {
                            Some(Iv { lo: a.lo.checked_sub(b.hi)?, hi: a.hi.checked_sub(b.lo)?, exact: a.exact && b.exact && (a.is_point() || b.is_point()) })
                        }
                        BOp::Mul => {
                            let products = [
                                a.lo.checked_mul(b.lo)?,
                                a.lo.checked_mul(b.hi)?,
                                a.hi.checked_mul(b.lo)?,
                                a.hi.checked_mul(b.hi)?,
                            ];
                            Some(Iv { lo: *products.iter().min()?, hi: *products.iter().max()?, exact: a.exact && b.exact && (a.is_point() || b.is_point()) })
                        }
                        // A non-negative dividend and a positive divisor: the
                        // quotient's ends are the ends' quotients, and a
                        // remainder never reaches the divisor.
                        BOp::Div if a.lo >= 0 && b.lo > 0 => {
                            Some(Iv { lo: a.lo.checked_div(b.lo)?, hi: a.hi.checked_div(b.hi)?, exact: a.exact && b.exact && b.is_point() })
                        }
                        BOp::Mod if a.lo >= 0 && b.lo > 0 => {
                            Some(Iv { lo: 0, hi: a.hi.checked_rem(b.hi)?.min(b.hi - 1), exact: a.exact && b.exact && b.is_point() && a.is_point() })
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }

        /// Whether a comparison is statically true or false, from its arms'
        /// intervals. `None` is "either": the caller then takes the union.
        fn truth(&self, cond: OpId) -> Option<bool> {
            let Op::Binary { op, a, b } = *self.k.at(cond) else {
                return None;
            };
            let a = self.bounds(a)?;
            let b = self.bounds(b)?;
            match op {
                BOp::Cmplt if a.hi < b.lo => Some(true),
                BOp::Cmplt if a.lo >= b.hi => Some(false),
                BOp::Cmpgt if a.lo > b.hi => Some(true),
                BOp::Cmpgt if a.hi <= b.lo => Some(false),
                BOp::Cmpge if a.lo >= b.hi => Some(true),
                BOp::Cmpge if a.hi < b.lo => Some(false),
                BOp::Eq if a.is_point() && b.is_point() && a.lo == b.lo => Some(true),
                BOp::Eq if a.hi < b.lo || b.hi < a.lo => Some(false),
                BOp::NotEq if a.hi < b.lo || b.hi < a.lo => Some(true),
                BOp::NotEq if a.is_point() && b.is_point() && a.lo == b.lo => Some(false),
                _ => None,
            }
        }

        /// Narrow a select arm's interval with the condition it is taken
        /// under, when the arm is one of the condition's own operands. Every
        /// step is implied by the comparison, so this is sound.
        fn refine(&self, cond: OpId, arm: OpId, taken: bool, (mut lo, mut hi): (i64, i64)) -> (i64, i64) {
            let Op::Binary { op, a, b } = *self.k.at(cond) else {
                return (lo, hi);
            };
            // The comparison is `x <op> y`, and the arm is `x` (left) or `y`.
            let (Some(x), Some(y)) = (self.bounds(a), self.bounds(b)) else {
                return (lo, hi);
            };
            let left = arm == a;
            let right = arm == b;
            if !left && !right {
                return (lo, hi);
            }
            match (op, taken, left) {
                (BOp::Cmplt, true, true) => hi = hi.min(y.hi - 1),
                (BOp::Cmplt, true, false) => lo = lo.max(x.lo + 1),
                (BOp::Cmplt, false, true) => lo = lo.max(y.lo),
                (BOp::Cmplt, false, false) => hi = hi.min(x.hi),
                (BOp::Cmpgt, true, true) => lo = lo.max(y.lo + 1),
                (BOp::Cmpgt, true, false) => hi = hi.min(x.hi - 1),
                (BOp::Cmpgt, false, true) => hi = hi.min(y.hi),
                (BOp::Cmpgt, false, false) => lo = lo.max(x.lo),
                (BOp::Cmpge, true, true) => lo = lo.max(y.lo),
                (BOp::Cmpge, true, false) => hi = hi.min(x.hi),
                (BOp::Cmpge, false, true) => hi = hi.min(y.hi - 1),
                (BOp::Cmpge, false, false) => lo = lo.max(x.lo + 1),
                (BOp::Eq, true, _) => {
                    lo = lo.max(y.lo);
                    hi = hi.min(y.hi);
                }
                _ => {}
            }
            (lo, hi)
        }

        /// Print the expression tree under an index, with each term's interval.
        fn trace(&self, value: OpId, depth: usize) {
            let interval = self.bounds(value);
            let name = format!(" %{value}");
            match interval {
                Some(iv) => eprintln!("libskamandros:   {}{value}{name} {:?} bound {:#?}", "  ".repeat(depth), self.k.at(value), (iv.lo, iv.hi, iv.exact)),
                None => eprintln!("libskamandros:   {}{value}{name} {:?} bound None", "  ".repeat(depth), self.k.at(value)),
            }
            if depth >= 8 {
                return;
            }
            match *self.k.at(value) {
                Op::Binary { a, b, .. } => {
                    self.trace(a, depth + 1);
                    self.trace(b, depth + 1);
                }
                Op::Select { if_true, if_false, .. } => {
                    self.trace(if_true, depth + 1);
                    self.trace(if_false, depth + 1);
                }
                _ => {}
            }
        }
    }

    /// The guard conditions the `loops` stack implies: `%i = loop %c` with `%c`
    /// a comparison (or a cast of one) means the comparison holds in the body.
    fn guards_of(k: &Kernel, loops: &[OpId]) -> Vec<(BOp, OpId, OpId)> {
        let mut out = Vec::new();
        for loop_op in loops {
            let Op::VirtLoop { bound, .. } = *k.at(*loop_op) else {
                continue;
            };
            let cond = match *k.at(bound) {
                Op::Cast { src, .. } => src,
                _ => bound,
            };
            if let Op::Binary { op, a, b } = *k.at(cond)
                && matches!(op, BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq)
            {
                out.push((op, a, b));
            }
        }
        out
    }

    /// Fold the index at `offset` and refuse a maximum page past the
    /// parameter's declaration. `moved` is the pages one access names.
    ///
    /// Only an **exact** interval is refused. An inexact over-reach is counted
    /// (`unfolded`), exactly like an index the analysis cannot bound at all:
    /// the check refuses what it proves and skips what it cannot decide.
    fn check_one(
        k: &Kernel,
        at: OpId,
        param: OpId,
        offset: OpId,
        moved: i64,
        loops: &[OpId],
        unfolded: &mut u32,
        grid: Option<(i64, i64)>,
    ) -> Result<(), ttStatus> {
        let Some(pages) = param_pages(k, param) else {
            return Ok(());
        };
        let mut induction: BTreeMap<OpId, Iv> = BTreeMap::new();
        for loop_op in loops {
            let Op::VirtLoop { bound, .. } = *k.at(*loop_op) else {
                continue;
            };
            // A loop's trip index is in `0..trips-1`. A literal bound is the
            // usual case; a band loop's bound is `%per = base + (site < rem)`,
            // which is not a literal but has a known upper end, and using it
            // is sound. Without this every band loop's induction was unknown
            // and so was every page index it fed.
            let base = Ctx { k, induction: &induction, grid, guards: Vec::new() };
            let upper = match k.const_i32(bound) {
                Some(trips) if trips >= 0 => Some(i64::from(trips)),
                Some(_) => None,
                None => base.bounds(bound).map(|iv| iv.hi),
            };
            if let Some(upper) = upper.filter(|&hi| hi >= 1) {
                induction.insert(*loop_op, Iv { lo: 0, hi: upper - 1, exact: true });
            }
        }
        let ctx = Ctx { k, induction: &induction, grid, guards: guards_of(k, loops) };
        let name = |param: OpId| format!("%{param}");
        let Some(last) = ctx.bounds(offset) else {
            *unfolded += 1;
            if std::env::var_os("SKAM_LOG_FOLD").is_some() {
                eprintln!("libskamandros: unfolded page index: parameter {} at op {at}, offset {} = {:?}", name(param), offset, k.at(offset),);
                ctx.trace(offset, 1);
            }
            return Ok(());
        };
        let last_page = last.hi.saturating_add(moved).saturating_sub(1);
        if last_page >= i64::from(pages) {
            if !last.exact {
                // In range or not is not decidable here (the band prologue's
                // `start + per <= items` is the measured case): skip, count,
                // and say so under `SKAM_LOG_FOLD`.
                *unfolded += 1;
                if std::env::var_os("SKAM_LOG_FOLD").is_some() {
                    eprintln!(
                        "libskamandros: unverifiable page index: parameter {} at op {at}, offset {} = {:?} bound {:#?} (inexact)",
                        name(param),
                        offset,
                        k.at(offset),
                        (last.lo, last.hi),
                    );
                    ctx.trace(offset, 1);
                }
                return Ok(());
            }
            let elements = param_elements(k, param).unwrap_or(0);
            eprintln!(
                "libskamandros: {}: parameter {} declares {elements} element(s) = {pages} page(s), but page index {:?} at op {at} reaches page {last_page}",
                ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW,
                name(param),
                k.at(offset),
            );
            return Err(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW);
        }
        if std::env::var_os("SKAM_LOG_FOLD").is_some() && !last.exact {
            eprintln!("libskamandros: page index: parameter {} at op {at} bound {:#?} (inexact, in range)", name(param), (last.lo, last.hi));
        }
        Ok(())
    }

    // The program's tile extents, when its `grid` line is constant: the bound
    // that makes `grid.x`/`grid.y` a known interval instead of an unknown.
    let grid = {
        let mut extents = None;
        for (_, op) in k.ops() {
            if let Op::Grid { x, y } = *op {
                extents = match (k.const_i32(x), k.const_i32(y)) {
                    (Some(x), Some(y)) => Some((i64::from(x), i64::from(y))),
                    _ => None,
                };
                break;
            }
        }
        extents
    };
    let mut loops: Vec<OpId> = Vec::new();
    let mut unfolded = 0u32;
    for (at, op) in k.ops() {
        match *op {
            Op::VirtLoop { .. } => loops.push(at),
            Op::VirtEndLoop => {
                loops.pop();
            }
            Op::Copy { dst, src, dst_offset, src_offset, shape, .. } => {
                let (param, offset) = if k.is_buffer(dst) && k.is_param(src) {
                    (src, src_offset)
                } else if k.is_param(dst) && k.is_buffer(src) {
                    (dst, dst_offset)
                } else {
                    continue;
                };
                let moved = match crate::dtype::access_shape(shape)? {
                    RegShape::Tile => 1,
                    RegShape::Block { m, n } => i64::from(m) * i64::from(n),
                    // A row or column index names a row inside a page, not a
                    // page: `narrow_pair` divides it by the page's rows.
                    _ => continue,
                };
                check_one(k, at, param, offset, moved, &loops, &mut unfolded, grid)?;
            }
            Op::Load { buffer, offset, shape, .. } if k.is_param(buffer) => {
                let moved = match crate::dtype::access_shape(shape)? {
                    RegShape::Tile => 1,
                    RegShape::Block { m, n } => i64::from(m) * i64::from(n),
                    _ => continue,
                };
                check_one(k, at, buffer, offset, moved, &loops, &mut unfolded, grid)?;
            }
            _ => {}
        }
    }
    if unfolded > 0 && crate::passes::debug::debug_at(crate::passes::debug::DEBUG_EVENTS) {
        eprintln!("libskamandros: {unfolded} parameter page index(es) did not fold; they are left to the runtime address");
    }
    Ok(())
}

/// Detect the blocks this pass can strip, and rewrite every consumer's page
/// index to the channel-major slot. The rewritten constants are new ops before
/// the access; the program's own offset expressions (the `add %prev %one`
/// chain) are left to the reader head.
fn strip_blocks(k: &Kernel, banks: u32) -> Result<(Option<Kernel>, Strips), ttStatus> {
    let mut strips = Strips::default();
    let mut detected: Vec<Strip> = Vec::new();
    for (cb, op) in k.ops() {
        let Op::CbId { dtype, page, len: pages, .. } = *op else {
            continue;
        };
        if !matches!(unit_of(page, dtype), Ok((RegShape::Tile, _, _))) {
            continue;
        }
        // A one-page block is the page walk itself: there is no run to form.
        if pages < 2 {
            continue;
        }
        let Some(strip) = strip_run(k, cb, pages, banks) else {
            continue;
        };
        // A run that would read past its tensor is refused, not wrapped into
        // whatever follows the tensor's last page in that channel. A runtime
        // first page cannot be bounded here; a constant one can.
        if let Some(first) = k.const_i32(strip.first) {
            let first = u32::try_from(first).map_err(|_| ttStatus::TT_ERROR_NEGATIVE_INDEX)?;
            let pages_of = param_pages(k, strip.src).ok_or_else(|| crate::status::internal_bug("lower: a stripped parameter has no constant extent"))?;
            let end = first.checked_add(pages).ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            if end > pages_of {
                eprintln!(
                    "libskamandros: {}: stripped block of {pages} pages from tensor page {first} reads past the parameter's {pages_of} pages",
                    ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW
                );
                return Err(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW);
            }
        }
        detected.push(strip);
    }
    if detected.is_empty() {
        return Ok((None, strips));
    }
    // Every consumer page, from the original page numbers.
    let mut edits: Vec<(OpId, u32)> = Vec::new();
    for strip in &detected {
        strips.layouts.insert(strip.cb, strip.layout);
        strips.heads.insert(strip.head, Strip { cb: strip.cb, src: strip.src, head: strip.head, first: strip.first, layout: strip.layout });
        for (at, op) in k.ops() {
            let page = match *op {
                Op::Load { buffer, offset, .. } | Op::Store { buffer, offset, .. } if buffer == strip.cb => k.const_i32(offset),
                Op::Copy { src: buffer, src_offset, .. } if buffer == strip.cb => k.const_i32(src_offset),
                _ => None,
            };
            if let Some(page) = page {
                let page = u32::try_from(page).map_err(|_| crate::status::internal_bug("lower: a negative cb page"))?;
                if page < strip.layout.pages {
                    let slot = strip_slot(&strip.layout, page);
                    if slot != page {
                        edits.push((at, slot));
                    }
                }
            }
        }
    }
    let mut rewritten = k.clone();
    for (at, slot) in edits {
        let id = rewritten.insert_op_before(at, OpKind::Virtual, Op::const_op(DType::I32, slot));
        match &mut rewritten.ops[at].op {
            Op::Load { offset, .. } => *offset = id,
            Op::Store { offset, .. } => *offset = id,
            Op::Copy { src_offset, .. } => *src_offset = id,
            _ => {
                return Err(crate::status::internal_bug("lower: a cb page remap landed on an op without that page"));
            }
        }
    }
    // The page copies the head replaces: every reader copy of the block except
    // the one for page 0.
    for (at, op) in k.ops() {
        let Op::Copy { dst, dst_offset, ref span, .. } = *op else {
            continue;
        };
        if !strips.layouts.contains_key(&dst) || !span.is_whole() {
            continue;
        }
        if let Some(page) = k.const_i32(dst_offset)
            && page > 0
        {
            strips.tails.insert(at);
        }
    }
    Ok((Some(rewritten), strips))
}

impl Kernel {
    /// Kernel-start address-modifier setup for Blackhole: ADDR_MOD_7 invariant
    /// zero-advance and ADDR_MOD_6 invariant dest += 2, on the math core.
    pub(crate) fn lower_setup(&mut self) -> Result<(), ttStatus> {
        if !matches!(self.target, Target::Blackhole) {
            return Ok(());
        }
        // `_llk_math_hw_configure_` (`llk_math_common.h:33-76`): ADDR_MOD_7 is
        // invariant zero-advance and ADDR_MOD_6 is invariant dest += 2, on every
        // kernel. Thread config persists across launches, so a previous
        // program's parked increments in these entries would walk this
        // program's SFPU rows — program the invariants at kernel start, as
        // tt-metal's init does. The SFPU loads/stores carry AddrMod 7.
        //
        // The anchor is the first virtual op when there is one, else the
        // current head: the words land after any leading run of machine ops
        // from an earlier pass (the matmul prelude) and before the virtual
        // bodies they configure. Every insert goes before the fixed anchor,
        // so the four words keep program order.
        let mut first = None;
        let mut anchor = None;
        for (id, kind, _) in self.ops_with_kind() {
            if first.is_none() {
                first = Some(id);
            }
            if kind == OpKind::Virtual {
                anchor = Some(id);
                break;
            }
        }
        let anchor = anchor.or(first);
        let words = [
            crate::lower::fpu::thread_word(&[
                (thread::ADDR_MOD_AB_SEC7_SrcAIncr, 0),
                (thread::ADDR_MOD_AB_SEC7_SrcBIncr, 0),
                (thread::ADDR_MOD_AB_SEC7_SrcAClear, 0),
                (thread::ADDR_MOD_AB_SEC7_SrcBClear, 0),
                (thread::ADDR_MOD_AB_SEC7_SrcACR, 0),
                (thread::ADDR_MOD_AB_SEC7_SrcBCR, 0),
            ])?,
            crate::lower::fpu::thread_word(&[
                (thread::ADDR_MOD_DST_SEC7_DestIncr, 0),
                (thread::ADDR_MOD_DST_SEC7_DestCR, 0),
                (thread::ADDR_MOD_DST_SEC7_DestClear, 0),
                (thread::ADDR_MOD_DST_SEC7_DestCToCR, 0),
                (thread::ADDR_MOD_DST_SEC7_FidelityClear, 0),
                (thread::ADDR_MOD_DST_SEC7_FidelityIncr, 0),
            ])?,
            crate::lower::fpu::thread_word(&[
                (thread::ADDR_MOD_AB_SEC6_SrcAIncr, 0),
                (thread::ADDR_MOD_AB_SEC6_SrcBIncr, 0),
                (thread::ADDR_MOD_AB_SEC6_SrcAClear, 0),
                (thread::ADDR_MOD_AB_SEC6_SrcBClear, 0),
                (thread::ADDR_MOD_AB_SEC6_SrcACR, 0),
                (thread::ADDR_MOD_AB_SEC6_SrcBCR, 0),
            ])?,
            crate::lower::fpu::thread_word(&[
                (thread::ADDR_MOD_DST_SEC6_DestIncr, 2),
                (thread::ADDR_MOD_DST_SEC6_DestCR, 0),
                (thread::ADDR_MOD_DST_SEC6_DestClear, 0),
                (thread::ADDR_MOD_DST_SEC6_DestCToCR, 0),
            ])?,
        ];
        match anchor {
            Some(anchor) => {
                for op in words {
                    self.insert_op_before(anchor, Core::Math, op);
                }
            }
            None => {
                for op in words {
                    self.push(Core::Math, op);
                }
            }
        }
        Ok(())
    }
}

impl Kernel {
    /// Remove every virtual op from the live program order, keeping slab entries.
    pub(crate) fn lower_cleanup(&mut self) {
        let ids: Vec<crate::kernel::OpId> = self.ops_with_kind().filter(|(_, kind, _)| *kind == OpKind::Virtual).map(|(id, _, _)| id).collect();
        for id in ids {
            self.unlink(id);
        }
    }
}

#[cfg(test)]
mod magic_tests {
    use super::effects::magic_u32;

    fn udiv(n: u32, magic: u32, more: u8) -> u32 {
        if magic == 0 {
            return n >> more;
        }
        let q = ((u64::from(n) * u64::from(magic)) >> 32) as u32;
        if more & 0x40 != 0 {
            let t = ((n - q) >> 1).wrapping_add(q);
            t >> (more & 0x1f)
        } else {
            q >> more
        }
    }

    #[test]
    fn magic_u32_matches_division() {
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for d in 1..20_000u32 {
            let (magic, more) = magic_u32(d);
            for i in 0..40 {
                let a = if i < 8 {
                    [0, 1, d.saturating_sub(1), d, d + 1, u32::MAX, 1 << 31, 123_456_789][i as usize]
                } else {
                    next()
                };
                assert_eq!(udiv(a, magic, more), a / d, "a={a} d={d} magic={magic:#x} more={more}");
            }
        }
    }
}
