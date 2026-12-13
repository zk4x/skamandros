// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Unified program to machine IR: the only step from the SSA program to the
//! machine.
//!
//! `load` configures and fills the unpacker, the register ops become
//! load/op/store bodies on the math core, `store_to` configures and drains the
//! packer, and the `wait`/`reserve`/`push`/`pop` the mover pass inserted become
//! the cb operations. The cores run as a cb paced by semaphores: the packer
//! hands a `Dst` register back, the unpacker publishes each loaded unit, and
//! the math core publishes each stored one.
//!
//! Lowering runs the simplest possible allocation: one `Dst` per value, one
//! lane-register pair per value, one cb per buffer, and no hardware limit.
//! [`crate::alloc::alloc`] is the pass that brings those inside the limits.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BOp, DType, Dim, Extent, Kernel, Op, OpId, RegShape, Span, UOp, access_shape, unit_of,
};
use crate::mir::{
    Bcast, BinarySfpOp, Cb, Core, Dst, ElwOp, IOp, LReg, MachineKernel, MirOp, PackMask, Target,
    UnarySfpOp,
};
use crate::riscv::reg;
use crate::status::ttStatus;
use tt_isa::cfg::blackhole::thread;

/// The `Dst` lock the math thread and the packer share: tt-metal's one
/// `MATH_PACK` semaphore, starting at zero (the math thread's turn).
pub const SEM_MATH_PACK: u8 = 6;
/// tt-metal's `semaphore::UNPACK_SYNC` (`ckernel_structs.h:20`): the unpacker
/// posts it when a config context is handed to the hardware and gets it once
/// the `MOP` is issued, so the RISC spin named by
/// [`crate::mir::MirOp::SemPollBelow`] bounds the contexts in flight.
pub const SEM_UNPACK_SYNC: u8 = 5;
pub const LOCK_SEMS: [(u8, u8); 2] = [(SEM_MATH_PACK, 0), (SEM_UNPACK_SYNC, 0)];

/// The L1-word l1_semaphore: one 32-bit word per circular-buffer operation edge the Sync Unit cannot
/// hold, placed in the kernel's data arena by
/// [`crate::alloc::plan_cbs`] and driven by the producer's `SW` and the
/// consumer's poll (`MirOp::L1Post`, `L1WaitFree`, `L1Wait`).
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
// per unpack-written `Dst` a body packs) pushed the fused linear-attention body
// to nine; sixteen keeps the arena's own 4-byte granularity.
pub const L1_SEMS: u8 = 16;
/// Host L1 semaphore ids this launch already uses. None: see [`L1_SEMS`].
pub const L1_SEMS_RESERVED: u8 = 0;

/// `Dst` rows one 32x32 F32 tile occupies (`tt_isa`'s SFPU row is 16 elements).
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
const MOVER_INDEX: [u8; 5] = [
    MOVER_PAIRS[0].0,
    MOVER_PAIRS[1].0,
    MOVER_PAIRS[2].0,
    MOVER_PAIRS[3].0,
    MOVER_PAIRS[4].0,
];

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
const MOVER_POOL: [u8; 10] = [
    reg::T6,
    reg::T4,
    reg::T0,
    reg::T1,
    reg::T2,
    reg::A5,
    reg::A7,
    reg::S2,
    reg::S3,
    reg::S4,
];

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
const PAGE_POOL: [u8; 8] = [
    reg::T0,
    reg::T1,
    reg::T2,
    reg::T6,
    reg::A2,
    reg::A3,
    reg::A4,
    reg::A5,
];

/// Registers the unpack role owns while publishing a computed scalar
/// (`stage_computed_scalar`). The value register is taken first and must
/// survive the CB circular-buffer operation encodings, which scratch `T0`/`T1`/`T2`/`T6`
/// (`encode.rs`); `A2`..`A5` are never clobbered, so the value takes the first
/// of them. The temporaries live only inside the cone evaluation (plain
/// RISC-V, no encoder scratch), so the encoder's scratch registers can back
/// the deeper cones. `take` pops from the end, so the value lands on `A2`.
const STAGE_POOL: [u8; 9] = [
    reg::T0,
    reg::T1,
    reg::T2,
    reg::T6,
    reg::T3,
    reg::A5,
    reg::A4,
    reg::A3,
    reg::A2,
];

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
        Pool {
            free: regs.to_vec(),
        }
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
        let counters: Vec<u8> = MOVER_PAIRS
            .iter()
            .flat_map(|(index, limit)| [*index, *limit])
            .collect();
        Pool {
            free: regs
                .iter()
                .copied()
                .filter(|reg| !counters.contains(reg))
                .collect(),
        }
    }

    fn take(&mut self) -> Result<u8, ttStatus> {
        self.free
            .pop()
            .ok_or(ttStatus::TT_ERROR_REGISTERS_EXHAUSTED)
    }

    fn give(&mut self, reg: u8) {
        self.free.push(reg);
    }
}

/// The simplest allocation: a `Dst` register per value and a lane-register
/// pair per value, minted in program order with no reuse.
struct Alloc {
    place: BTreeMap<OpId, Dst>,
    /// A block value's tiles, in row-major order. A tile value has none: its
    /// one home is `place`.
    block: BTreeMap<OpId, Vec<Dst>>,
    lreg: BTreeMap<OpId, (LReg, LReg)>,
}

impl Alloc {
    fn place_of(&self, value: OpId) -> Option<Dst> {
        self.place.get(&value).copied()
    }
}

/// Every `Dst` a value occupies: one for a tile, `m * n` for a block. Each has
/// its own liveness, so `alloc` can place them independently.
fn dst_regs(alloc: &Alloc, value: OpId) -> Result<Vec<Dst>, ttStatus> {
    if let Some(regs) = alloc.block.get(&value) {
        return Ok(regs.clone());
    }
    alloc.place_of(value).map(|reg| vec![reg]).ok_or_else(|| {
        crate::status::internal_bug(format_args!("lower: value {value} has no `Dst`"))
    })
}

/// The compiler's own cbs: a staging page for a computed value the Matrix Unit
/// reads. Placement is `plan_cbs`'s.
struct Plan {
    /// The cb of every buffer the program declares, by value.
    cb: BTreeMap<OpId, Cb>,
    /// The staging page of each value the FPU reads that is not a `load`.
    staged: BTreeMap<OpId, Cb>,
    /// The page a scalar launch argument is splatted into for the datapath: a
    /// mover reads the argument word and writes it, and the unpacker stages the
    /// page in `Dst` for the lane path.
    scalar_page: BTreeMap<OpId, Cb>,
    /// The page a computed scalar is splatted into for the datapath: the
    /// unpacker evaluates the cone itself, once per trip of the publish loop,
    /// replicates the word across the page's first four rows, and stages it into
    /// the value's `Dst` home. One page per scalar; see
    /// [`scalar_stagable`] for what qualifies and `stage_computed_scalar` for
    /// the publish.
    staged_scalar: BTreeMap<OpId, Cb>,
    /// Where each staged scalar is published: the innermost loop enclosing
    /// all its lane uses, or `None` for a loop-invariant scalar published
    /// once at its definition. At most one trip body holds the write and
    /// every read, so their circular-buffer operation counts match by construction.
    staged_publish_at: BTreeMap<OpId, Option<OpId>>,
    /// The byte offset of each parameter's launch-argument block, in program
    /// order. See [`crate::mover::arg_blocks`].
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
fn scalar_stagable(k: &Kernel, value: crate::ir::OpId) -> bool {
    if k.shape(value) != RegShape::Scalar {
        return false;
    }
    match *k.at(value) {
        Op::Const { .. } | Op::Variable { .. } | Op::GridCoord { .. } => true,
        // The induction; the bound never evaluates.
        Op::Loop { .. } => true,
        Op::Binary { op, a, b } => {
            (op.returns_bool() || int_op(op).is_some())
                && scalar_stagable(k, a)
                && scalar_stagable(k, b)
        }
        Op::Cast { src, dtype } => {
            matches!(
                (k.dtype(src), dtype),
                (DType::Bool, DType::Bool)
                    | (DType::Bool, DType::I32)
                    | (DType::I32, DType::Bool)
                    | (DType::I32, DType::I32)
            ) && scalar_stagable(k, src)
        }
        Op::Select {
            cond,
            if_true,
            if_false,
        } => {
            scalar_stagable(k, cond) && scalar_stagable(k, if_true) && scalar_stagable(k, if_false)
        }
        // A page-read f32 scalar (`load 1,1` of a reader-published row, the
        // packed fp8 gather's scale lane): the lane path reads it like a
        // staged computed scalar, and the unpacker evaluates the same form
        // per trip (`eval`'s `Load` arm reads the word out of L1, so the
        // offset cone must be stagable too). Anything else keeps the old
        // refusal, which names the missing lowering instead of staging
        // half a value.
        Op::Load { buffer, offset, .. } => {
            k.dtype(value) == DType::F32
                && matches!(*k.at(buffer), Op::Cb { .. })
                && scalar_stagable(k, offset)
        }
        _ => false,
    }
}

/// Mint the registers and cbs the lowering names: one `Dst` per value, one
/// lane-register pair per value, one cb per buffer, and the compiler's own
/// cbs (a reduce's 1.0 page, a staging page per computed `Src` operand).
///
/// Nothing here is limited by the hardware: the point of lowering with no reuse
/// is that a missing register is a `plan`-time error, not a silent overlay.
fn prepare(k: &Kernel, data_base: u32) -> Result<(Plan, MachineKernel, Alloc), ttStatus> {
    use crate::mir::{CbInfo, DstInfo};
    let mut m = MachineKernel::default();
    let mut place: BTreeMap<OpId, Dst> = BTreeMap::new();
    let mut block: BTreeMap<OpId, Vec<Dst>> = BTreeMap::new();
    let mut lreg: BTreeMap<OpId, (LReg, LReg)> = BTreeMap::new();
    // The one `Dst` region every `fill` writes, minted on the first one.
    let mut fill_reg: Option<Dst> = None;
    // A scalar launch argument a datapath op reads (`%x = mul %tile %pos`)
    // is not index arithmetic: no mover can hand a lane a value, so the
    // compiler stages it in a page and in a `Dst` region of its own.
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
        if crate::ir::broadcast_pair(k, &op).is_some() {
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
            Op::Loop { .. } => loop_stack.push(at),
            Op::EndLoop => {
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
                    let n = common
                        .iter()
                        .zip(stack.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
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
        // `Dst` region and no lane of its own.
        if let Op::Cast { src, dtype } = *op
            && crate::ir::tf32_cast_is_alias(k.dtype(src), dtype)
        {
            continue;
        }
        // A scalar is index arithmetic (it names a shape term), not a datapath
        // value: the movers evaluate it in RISC-V and it is packed nowhere. An
        // `acc` is the exception: a `1,1` acc still folds in a whole `Dst` tile
        // region and is packed from it. A computed scalar feeding a lane op is
        // the other exception: the unpacker stages it in `Dst` per trip.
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
        // program order), so every fill shares one `Dst` region. Giving each
        // its own would pin one slot per fill for the whole kernel: the
        // allocator's live ranges are positions in the role-grouped op list, so
        // the packer's read at the end makes the region look live throughout.
        if matches!(*op, Op::FillCb { .. }) {
            let reg = match fill_reg {
                Some(reg) => reg,
                None => {
                    let reg = m.dsts.push(DstInfo {
                        dtype,
                        shape: [32, 32],
                    });
                    fill_reg = Some(reg);
                    reg
                }
            };
            place.insert(id, reg);
            while usize::from(m.lregs.len()) < usize::from(crate::alloc::LREGS) {
                m.lregs.push(dtype);
            }
            lreg.insert(id, (LReg(0), LReg(1)));
            continue;
        }
        // A block is `m * n` tile regions, each with its own liveness.
        let (tm, tn) = k.shape(id).tiles();
        let count = (tm * tn) as usize;
        let mut regs: Vec<Dst> = Vec::with_capacity(count);
        for _ in 0..count {
            regs.push(m.dsts.push(DstInfo {
                dtype,
                shape: [32, 32],
            }));
        }
        place.insert(id, regs[0]);
        if count > 1 {
            block.insert(id, regs);
        }
        // A body's lanes are the hardware's own: lane 0 is the input and lane 1
        // the output of every row body, with 2..7 as the scratch the bodies
        // name (an `exp2` or a reciprocal needs all six).
        while usize::from(m.lregs.len()) < usize::from(crate::alloc::LREGS) {
            m.lregs.push(dtype);
        }
        lreg.insert(id, (LReg(0), LReg(1)));
    }
    // The block values' `Dst` sections are assembled by `lower_with`, after
    // the operand walk has decided which of them enter `Dst` at all.
    // One element width for the whole bank: a value that needs more than 16 bits
    // forces 32-bit mode, which tt-metal calls `DST_ACCUM_MODE`. A `tf32` value
    // is a 32-bit `f32` in `Dst`, so it counts as wide.
    let wide = place
        .keys()
        .any(|v| matches!(k.dtype(*v), DType::F32 | DType::Tf32 | DType::I32));
    m.dst_is_16_bit = !wide;

    let mut plan = Plan {
        cb: BTreeMap::new(),
        staged: BTreeMap::new(),
        scalar_page: BTreeMap::new(),
        staged_scalar: BTreeMap::new(),
        staged_publish_at: staged_publish_at,
        arg_block: Vec::new(),
        expand: BTreeMap::new(),
    };
    for (id, op) in k.ops() {
        if let Op::Cb {
            dtype, page, len, ..
        } = *op
        {
            let cb = m.cbs.push(CbInfo::unplaced(dtype, page, len));
            plan.cb.insert(id, cb);
        }
    }
    // A `max` reduce's `SrcB` row of 1.0 is the program's: the parser mints the
    // page and its `fill`, so it is an `Op::Cb` of the kernel like every other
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
            // A scalar launch argument is not packed from `Dst`: the mover
            // fills its page from the argument word (`lower_scalar_page`).
            if scalar_operands.contains(&value) {
                continue;
            }
            // A computed scalar feeding a lane op is not packed from `Dst`
            // either: the unpacker stages its own page per trip
            // (`stage_computed_scalar`).
            if staged_scalars.contains(&value) || staged_scalars.contains(&operand) {
                continue;
            }
            uses.entry(value)
                .and_modify(|(_, last)| *last = at)
                .or_insert((at, at));
        }
    }
    // First use is the program order the page is handed out in; a value's last
    // use is when the page becomes free again. Values whose first use is the
    // same op overlap (a `matmul` reads two staged operands at once) and take
    // different pages.
    let mut ordered: Vec<(OpId, OpId, OpId)> = uses
        .iter()
        .map(|(&value, &(first, last))| (first, last, value))
        .collect();
    ordered.sort_by_key(|(first, _, _)| *first);
    let mut active: Vec<(DType, Cb, OpId)> = Vec::new();
    let mut idle: Vec<(DType, Cb)> = Vec::new();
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
            None => m.cbs.push(CbInfo::unplaced(dtype, [32, 32], 1)),
        };
        active.push((dtype, cb, last));
        plan.staged.insert(value, cb);
    }
    // A datapath scalar's page: the mover writes the argument word into every
    // element (the SFPU lane read takes a row; the FPU's `SrcB` broadcast reads
    // face 0's first element), and the unpacker stages it in `Dst` once.
    for (id, _) in k.ops() {
        if !scalar_operands.contains(&id) {
            continue;
        }
        let dtype = k.dtype(id);
        let cb = m.cbs.push(CbInfo::unplaced(dtype, [32, 32], 1));
        plan.scalar_page.insert(id, cb);
    }
    // A computed scalar's page: the unpacker writes the word itself, once per
    // trip of the publish loop, and stages the first four rows in `Dst`. One
    // page per scalar: sharing would need liveness across trip loops for
    // 4 KiB.
    for id in &staged_scalars {
        let dtype = k.dtype(*id);
        let cb = m.cbs.push(CbInfo::unplaced(dtype, [32, 32], 1));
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
    m.mcast = vec![crate::mir::McastSite::default(); plan.expand.len()];
    m.grid = crate::compile::grid_terms(k)?;
    m.params = crate::compile::parameter_kinds(k);
    plan.arg_block = crate::mover::arg_blocks(&m.params);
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
    if let Some((tile, narrow)) = crate::ir::broadcast_pair(k, op) {
        // A scalar *constant* narrow is the binary lane op's immediate
        // (`scalar_const`), not a page: the datapath reads it as a word, and
        // the tile beside it takes the lane path through `Dst`. Neither is a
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
            // same `Dst` region.
            Op::Cast { src, dtype } if crate::ir::tf32_cast_is_alias(k.dtype(src), dtype) => {
                at = src;
            }
            // An elementwise `max`/`min` against an accumulator writes back
            // into it: tt-metal's `binary_max_tile` overwrites `reduce_dst_idx`
            // (`compute_common.hpp:255-303`), so the value's home is the
            // accumulator's `Dst` tile.
            Op::Binary {
                op: BOp::Max | BOp::Min,
                a,
                b,
            } if k.is_acc(a) || k.is_acc(b) => {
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
    /// Lower the verified SSA program to the machine IR, with one register per
    /// value and no hardware limit applied, over the smallest data arena
    /// ([`tt_isa::arch::blackhole::l1::DATA`]).
    ///
    /// The launch path lowers with [`Kernel::lower_at_for`] instead, because its
    /// program block may be larger; the tests use this form.
    #[cfg(test)]
    pub fn lower(&self) -> Result<MachineKernel, ttStatus> {
        self.lower_at_for(
            tt_isa::arch::blackhole::l1::DATA.base as u32,
            Target::Blackhole,
        )
    }

    /// Lower for `target` over an arena starting at `data_base` (the top of the
    /// module's kernel config block, which the caller sizes from its programs).
    pub fn lower_at_for(&self, data_base: u32, target: Target) -> Result<MachineKernel, ttStatus> {
        lower_with(self, data_base, target)
    }
}

/// Whether a loop bound is a comparison cast to i32: a zero-or-one-trip body,
/// the program's branch. One trip at most, so it lowers to `IfNonZero` (which
/// the deadlock model may skip) instead of a counted loop.
fn branch_bound(k: &Kernel, bound: OpId) -> bool {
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

/// Lower `k` to the five programs, for `target`, over `data_base`.
fn lower_with(k: &Kernel, data_base: u32, target: Target) -> Result<MachineKernel, ttStatus> {
    // A reader block whose pages the program walks in tensor order is one
    // contiguous run per DRAM channel, so the block can be fetched as a
    // channel's whole run in one request (tt-metal's `num_contiguous_pages`,
    // `tensor_accessor.h:181-222`, read by `ShardPagesAddressIterator`). The
    // block's cb layout becomes channel-major inside the block, and every
    // consumer's page index is rewritten to match.
    //
    // The channel count is the open device's, not an architecture constant:
    // this part has seven enabled channels, a full part eight. The count is
    // read here, where the layout is realized (host side, during lowering), so
    // the IR above it never carries a bank count and the layout is the one the
    // launch's argument table and the mover's page-to-channel step will use.
    // With no device open there is no count to realize a device layout with,
    // so the block keeps the general page walk instead of guessing a maximum.
    // Quasar keeps the page walk too.
    let banks = if target == Target::Blackhole {
        u32::try_from(crate::runtime::dram_channels().len())
            .ok()
            .filter(|banks| *banks > 0)
    } else {
        None
    };
    let (rewritten, strips) = match banks {
        Some(banks) => strip_blocks(k, banks)?,
        None => (None, Strips::default()),
    };
    let k = rewritten.as_ref().unwrap_or(k);
    let strips = &strips;
    let (plan, mut m, alloc) = prepare(k, data_base)?;
    m.target = target;
    // Where this core's logical grid coordinate is staged. The two chips'
    // launches put it in different words; `%x = grid.x` reads it in RISC-V.
    m.core_info = match target {
        Target::Blackhole => crate::mir::CORE_INFO,
        Target::Quasar => crate::mir::QUASAR_CORE_INFO,
    };
    let alloc = &alloc;

    // The dtype a value occupies `Dst` with. 16-bit mode stores every value as
    // a bf16 element, the `bool` lane's `-1` pattern included; 32-bit mode holds
    // bf16 as the f32 it widens to, so the packer is the only thing that rounds
    // it, at the bf16 buffer it lands in.
    let wide = !m.dst_is_16_bit;
    let storage = |dtype: crate::ir::DType| {
        if dtype == crate::ir::DType::Tf32 {
            // A `tf32` value is an `f32` element in `Dst`: only the `Src` unpack
            // truncates it.
            crate::ir::DType::F32
        } else if !wide {
            crate::ir::DType::Bf16
        } else if dtype == crate::ir::DType::Bf16 {
            crate::ir::DType::F32
        } else {
            dtype
        }
    };
    // The launch argument index of every parameter, in program order: a scalar
    // parameter's value is loaded from its pair in the arguments array.
    let mut param: BTreeMap<crate::ir::OpId, u32> = BTreeMap::new();
    let mut next = 0u32;
    for (id, op) in k.ops() {
        match *op {
            Op::Param { .. } | Op::Variable { .. } => {
                param.insert(id, next);
                next += 1;
            }
            _ => {}
        }
    }
    // The induction value of every loop being lowered, innermost last: a bound
    // may name an outer loop's index, whose value is its counter register.
    let mut loops: Vec<crate::ir::OpId> = Vec::new();
    // Where each compute loop's `Unpack` head starts in the machine stream,
    // by depth. A consumer below the expand's nest inserts the arrival wait
    // here rather than in its own body: the arrival's rate is the expand's
    // nest, and the consumer can run once per deeper trip.
    let mut compute_loop_at: Vec<usize> = Vec::new();
    let mut branches: Vec<bool> = Vec::new();
    // An expand arrival the unpacker has not consumed yet, per page: the
    // expand op lowered it, the next load of the same cb consumes it (the
    // unpacker's wait, then its done count). The arrival carries the
    // expand's loop nest — its trip rate. A wait runs once per arrival
    // (the FIFO: later consumer trips find nothing), so the DONE count
    // must run at the expand's rate, not the wait's: the Pop that releases
    // it has to sit in the expand's nest. Anything left here at the end
    // is a page published with no consumer in sight, which would hang the
    // next trip's done wait, so it is refused loudly.
    let mut expand_arrival: Vec<(Cb, usize, Vec<crate::ir::OpId>)> = Vec::new();
    // Expand arrivals a matmul already waited for, whose DONE count the
    // cb's Pop still owes. A Dst load counts DONE itself, right after the
    // unpack the wait guarded; a Matrix-unit operand is unpacked elsewhere,
    // so the wait runs at the first matmul and the count rides the Pop the
    // passes placed after the last use. (A writer drain of an expanded cb
    // is refused outright at the copy arm: the drain path cannot be
    // paced.) The recorded nest is the EXPAND's (the arrival rate): the
    // Pop must run at that rate, wherever the wait ran. A Pop in a deeper
    // nest would count once per consumer trip for one arrival; a Pop in a
    // shallower nest covers several arrivals with one count — both hang a
    // later trip's done wait, so only the rate-matching Pop releases.
    let mut expand_done_owed: Vec<(Cb, usize, Vec<crate::ir::OpId>)> = Vec::new();
    // The edge mask a pack of each value carries follows the value's shape: a
    // reduce's result keeps only its folded positions, and every value with the
    // same narrow shape keeps the same part — a `1,32` row 0, a `32,1` column 0.
    let mut acc_mask: BTreeMap<crate::ir::OpId, PackMask> = k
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
    // Who reads each value, and where it last does: a `matmul` reads its
    // operands' CB pages straight into `SrcA`/`SrcB` (a fold and a transpose
    // read their page the same way), so a page stays reserved until the last
    // of its readers, and only then is popped.
    let mut last_use: BTreeMap<crate::ir::OpId, crate::ir::OpId> = BTreeMap::new();
    let mut matmul_use: std::collections::BTreeSet<crate::ir::OpId> =
        std::collections::BTreeSet::new();
    let mut non_matmul_use: std::collections::BTreeSet<crate::ir::OpId> =
        std::collections::BTreeSet::new();
    // Whether anything but a copy's index reads a value: a copy's ends are its
    // operands, every other read is an index or a datapath operand.
    let mut other_use: std::collections::BTreeSet<crate::ir::OpId> =
        std::collections::BTreeSet::new();
    for (at, op) in k.ops() {
        // A type-level `tf32` cast names no page and no register of its own:
        // its source is the value every consumer sees.
        let transparent = match *op {
            Op::Cast { src, dtype } => crate::ir::tf32_cast_is_alias(k.dtype(src), dtype),
            _ => false,
        };
        for v in op.parameters() {
            if transparent {
                continue;
            }
            let home = owner(k, v);
            last_use.insert(home, at);
            if matches!(*op, Op::Copy { dst, src, .. } if v != dst && v != src) {
                continue;
            }
            other_use.insert(home);
            if let Some((tile, narrow)) = crate::ir::broadcast_pair(k, op)
                && (v == tile || v == narrow)
            {
                // A narrow operand that is a scalar *constant* is the binary
                // lane op's immediate (see `scalar_const`), not an FPU page, so
                // the tile still enters `Dst` and must be unpacked. A scalar
                // launch argument takes the same lane path: `lower` stages its
                // page in `Dst` and the tile operand enters `Dst` beside it, so
                // this is not an FPU broadcast either. A staged computed scalar
                // is the third such lane operand.
                let immediate = k.shape(narrow) == RegShape::Scalar
                    && (scalar_const(k, narrow).is_some()
                        || plan.scalar_page.contains_key(&narrow)
                        || plan.staged_scalar.contains_key(&narrow));
                if !immediate {
                    // The FPU's broadcast reads both operands from `Src` pages.
                    matmul_use.insert(home);
                    continue;
                }
            }
            match *op {
                Op::Matmul { a, b, .. } if v == a || v == b => {
                    matmul_use.insert(home);
                }
                // A reduce's operands are Src operands too: the fold runs on
                // the Src path from their pages, exactly as `matmul`'s do.
                Op::Sum { x, s, .. } if v == x || v == s => {
                    matmul_use.insert(home);
                }
                Op::Max { x, s, .. } if v == x || v == s => {
                    matmul_use.insert(home);
                }
                // The transpose's source is a page too: the f32 arm unpacks the
                // page face-transposed itself (`lower`'s `Transpose`), so a load
                // that only feeds one needs no `Dst` of its own.
                Op::Transpose { src } if v == src => {
                    matmul_use.insert(home);
                }
                _ => {
                    non_matmul_use.insert(home);
                }
            }
        }
    }
    // The page of a load that a `matmul` also reads is released at the last
    // reader, not at the load: the cb's read pointer must not move while the
    // Matrix Unit's unpack still points at it.
    // A block value's tiles are one `Dst` section: the math and pack hand the
    // whole thing over, the way tt-metal brackets a subblock with
    // `tile_regs_acquire`/`commit`/`wait`/`release`. A tile is a section of its
    // own and is not listed. A block only an `Src` reader consumes has no
    // register at all: the `Op::Load` arm below unpacks it straight into
    // `SrcA`/`SrcB` (a seeded load into its accumulator), so its tiles are no
    // section, and `alloc` would rightly refuse a section naming them.
    m.sections = alloc
        .block
        .iter()
        .filter(|(value, _)| {
            let value = **value;
            match *k.at(value) {
                Op::Load { into, .. } => {
                    into.is_none()
                        && (non_matmul_use.contains(&value) || !matmul_use.contains(&value))
                }
                _ => true,
            }
        })
        .map(|(_, regs)| regs.clone())
        .collect();
    // Which segment the walk is in: the reader's copies come first, then the
    // compute cb, then the writer's.
    let mut mover: Option<Core> = Some(Core::Reader);
    // The cb pages a reader writes twice before publishing them. Two writes to
    // one page are two NoC read responses into the same L1 bytes, and the NIU
    // may land them in either order, so the first is drained (`drain_niu`)
    // before the second is issued and the page ends as the later write left
    // it. A partial-page producer is exactly this pair: the prologue fill of a
    // one-page `A` cb (a `copy` from a zero page, taken over by the loop's
    // single push, `sync_cbs`) and the loop's row write of the same page.
    //
    // Built backwards: a page written again before the cb's next publish is
    // "written later", and the copy that wrote it first is where the barrier
    // goes, so the barrier sits in the prologue and not inside the loop.
    let mut later_writes: BTreeSet<(Cb, u32)> = BTreeSet::new();
    {
        let all: Vec<(OpId, Op)> = k.ops().map(|(id, op)| (id, op.clone())).collect();
        let mut since_push: BTreeMap<Cb, BTreeSet<u32>> = BTreeMap::new();
        for (_, op) in all.iter().rev() {
            match *op {
                Op::Push { cb, .. } => {
                    if let Some(cb) = plan.cb.get(&cb) {
                        since_push.remove(cb);
                    }
                }
                Op::Copy {
                    dst, dst_offset, ..
                } => {
                    if let (Op::Cb { dtype, page, .. }, Some(cb)) = (k.at(dst), plan.cb.get(&dst)) {
                        let (_, _, page_bytes) = crate::ir::unit_of(*page, *dtype)?;
                        let offset = k.const_i32(dst_offset).unwrap_or(0);
                        let page = if offset > 0 {
                            u32::try_from(offset)
                                .ok()
                                .and_then(|n| n.checked_mul(page_bytes))
                                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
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
        }
    }
    let push_sites = pair_expand_pushes(k, &plan.cb, &plan.expand);
    // Which expand sites a *packer* fills. A reader-filled page is produced by
    // the same core that multicasts it, in program order before the expand, so
    // the expand's own `niu_drain` already orders the fill against the NIU's
    // read and the PACKED wait is not only unnecessary but circular: a
    // multi-page reader fill is published by one push *after* the expand
    // (`sync_cbs`'s block run, so a receiver publishes only arrived pages), so
    // a leader waiting on that push's PACKED count would wait on itself. A
    // packer-filled page is written by T2 with no edge to the mover, and there
    // the PACKED count is the whole circular-buffer operation.
    let mut packer_fill: BTreeSet<usize> = BTreeSet::new();
    {
        let mut in_reader = true;
        let mut reader_ids: BTreeSet<OpId> = BTreeSet::new();
        for (id, op) in k.ops() {
            if matches!(*op, Op::EndReader) {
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
    // The cbs an expand delivers: a Dst-load of one of these must consume an
    // arrival (one static expand pairs with one static load; a second load
    // reuses the loaded SSA value instead of loading again). A load that
    // finds none is the 286fee68 shape — the old shared FIFO let the push
    // hook eat half the arrivals, so odd-site PACKED waits had no poster and
    // even-site loads ran with no GOT/DONE. Post-repair the push hook never
    // touches the FIFO, so an empty FIFO here means the program itself pairs
    // wrong (load before its expand, or more loads than expands): the load
    // would emit no GOT wait and no DONE count, and the next trip's DONE
    // wait would hang. Refused loudly; the silent skip is never correct.
    // (The per-site consumption <= arrival count holds structurally — a
    // consumption moves an appended entry — and `loops.len` is the trip
    // index: same static body means same trip template. Cross-loop trip-rate
    // equality stays runtime, per.)
    let mut expanded_cbs: BTreeSet<Cb> = BTreeSet::new();
    for (_, op) in k.ops() {
        if let Op::Expand { src, .. } | Op::ExpandPull { src, .. } = *op {
            if let Some(c) = plan.cb.get(&src) {
                expanded_cbs.insert(*c);
            }
        }
    }
    for (at, op) in k.ops() {
        // An op's id *is* the value it defines, so the arms name it `value`
        // without a field.
        let value = at;
        // A reduce's axis is its accumulator's shape (`ReduceDim::of`); the
        // verifier has already refused a `32,32` acc there, and a `matmul`
        // needs that same `32,32`.
        let reduce_dim = match *op {
            Op::Sum { acc, .. } | Op::Max { acc, .. } => {
                let Some(dim) = crate::ir::ReduceDim::of(k.shape(acc)) else {
                    return Err(crate::status::internal_bug(
                        "lower: a reduce accumulator has no fold",
                    ));
                };
                Some(dim)
            }
            _ => None,
        };
        match *op {
            // A scalar parameter is one launch-argument word. The movers read
            // it; when the datapath also reads it, the reader publishes it in
            // a page of its own and the unpacker stages that page.
            Op::Variable { .. } => {
                lower_scalar_page(&mut m, &plan, &param, alloc, value, mover)?;
            }
            Op::Const { .. }
            | Op::Param { .. }
            | Op::Cb { .. }
            | Op::Acc { .. }
            | Op::Grid { .. } => {}
            // A scalar is index arithmetic: it names a `Dim`, and the mover
            // evaluates it in RISC-V. The datapath has no scalar values, so
            // nothing here has to produce one -- except a computed scalar the
            // unpacker stages per trip for a lane op (`stage_computed_scalar`).
            Op::GridCoord { .. } => {}
            Op::Cast { .. }
            | Op::Bitcast { .. }
            | Op::Unary { .. }
            | Op::Binary { .. }
            | Op::Select { .. }
                if k.shape(value) == RegShape::Scalar =>
            {
                if let Some(cb) = plan.staged_scalar.get(&value).copied() {
                    // A scalar published per trip of a loop is emitted at that
                    // loop's head, not here; see the `Loop` arm below.
                    if plan
                        .staged_publish_at
                        .get(&value)
                        .copied()
                        .flatten()
                        .is_none()
                    {
                        stage_computed_scalar(&mut m, k, &plan, &param, &loops, &alloc, value, cb)?;
                    }
                }
            }

            Op::Loop { bound, .. } => {
                let depth = loops.len();
                if let Some(core) = mover {
                    // A mover segment's loop is that program's own: its own
                    // index/limit pair, its own temporaries, so `t5` (the NIU
                    // base) never holds an index.
                    let (_, limit) = *MOVER_PAIRS.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                    if branch_bound(k, bound) {
                        let mut ops = Vec::new();
                        let mut scratch = Pool::new(&MOVER_POOL);
                        scalar_with(
                            k,
                            &mut ops,
                            &param,
                            &loops,
                            bound,
                            limit,
                            &mut scratch,
                            &MOVER_INDEX,
                            &plan,
                            &m.cbs,
                        )?;
                        ops.push(MirOp::IfNonZero { cond: limit });
                        for op in ops {
                            m.push(core, op);
                        }
                        branches.push(true);
                        loops.push(value);
                        continue;
                    }
                    match bound_const(k, bound) {
                        Some(count) => m.push(core, MirOp::Loop { count }),
                        None => {
                            let mut ops = Vec::new();
                            let mut scratch = Pool::new(&MOVER_POOL);
                            scalar_with(
                                k,
                                &mut ops,
                                &param,
                                &loops,
                                bound,
                                limit,
                                &mut scratch,
                                &MOVER_INDEX,
                                &plan,
                                &m.cbs,
                            )?;
                            ops.push(MirOp::LoopReg { reg: limit });
                            for op in ops {
                                m.push(core, op);
                            }
                        }
                    }
                    branches.push(false);
                    loops.push(value);
                    continue;
                }
                // The compute roles' counter pairs, one level each. A program's
                // own loop nest and a block tile loop inside it share them; the
                // table has seven and every role's encoder reads the same one.
                let (_, limit) = *COMPUTE_PAIRS
                    .get(depth)
                    .ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
                compute_loop_at.push(m.ops.len());
                if branch_bound(k, bound) {
                    for role in [Core::Unpack, Core::Math, Core::Pack] {
                        let mut ops = Vec::new();
                        let mut scratch = Pool::new(&SCRATCH);
                        scalar_with(
                            k,
                            &mut ops,
                            &param,
                            &loops,
                            bound,
                            limit,
                            &mut scratch,
                            &COMPUTE_INDEX,
                            &plan,
                            &m.cbs,
                        )?;
                        ops.push(MirOp::IfNonZero { cond: limit });
                        for op in ops {
                            m.push(role, op);
                        }
                    }
                    branches.push(true);
                    loops.push(value);
                    continue;
                }
                match bound_const(k, bound) {
                    Some(count) => {
                        m.push(Core::Unpack, MirOp::Loop { count });
                        m.push(Core::Math, MirOp::Loop { count });
                        m.push(Core::Pack, MirOp::Loop { count });
                    }
                    None => {
                        // A symbolic bound is RISC-V arithmetic in the role,
                        // like the C loop of a tt-metal kernel; the limit ends
                        // in the pair's limit register and the branch reads it.
                        for role in [Core::Unpack, Core::Math, Core::Pack] {
                            let mut ops = Vec::new();
                            let mut scratch = Pool::new(&SCRATCH);
                            scalar_with(
                                k,
                                &mut ops,
                                &param,
                                &loops,
                                bound,
                                limit,
                                &mut scratch,
                                &COMPUTE_INDEX,
                                &plan,
                                &m.cbs,
                            )?;
                            ops.push(MirOp::LoopReg { reg: limit });
                            for op in ops {
                                m.push(role, op);
                            }
                        }
                    }
                }
                branches.push(false);
                loops.push(value);
                // A computed scalar published per trip of this loop: the
                // innermost body enclosing all its lane uses. The publish lands
                // at the loop head, after the markers, so every use runs after
                // it on every trip, and the write and the reads share one
                // body -- their circular-buffer operation counts match by construction.
                let mut publish: Vec<(OpId, Cb)> = Vec::new();
                for (v, at) in &plan.staged_publish_at {
                    if *at == Some(value) {
                        if let Some(cb) = plan.staged_scalar.get(v).copied() {
                            publish.push((*v, cb));
                        }
                    }
                }
                for (v, cb) in publish {
                    stage_computed_scalar(&mut m, k, &plan, &param, &loops, &alloc, v, cb)?;
                }
            }
            Op::EndLoop => {
                loops.pop();
                compute_loop_at.pop();
                if branches.pop().unwrap_or(false) {
                    if let Some(core) = mover {
                        m.push(core, MirOp::EndIf);
                        continue;
                    }
                    for role in [Core::Unpack, Core::Math, Core::Pack] {
                        m.push(role, MirOp::EndIf);
                    }
                    continue;
                }
                if let Some(core) = mover {
                    m.push(core, MirOp::EndLoop);
                    continue;
                }
                m.push(Core::Unpack, MirOp::EndLoop);
                m.push(Core::Math, MirOp::EndLoop);
                m.push(Core::Pack, MirOp::EndLoop);
            }
            // The markers split the one list into the reader's segment, the
            // compute cb and the writer's.
            Op::EndReader => {
                mover = None;
                continue;
            }
            // tt-metal's `tile_regs_acquire`: wait until `MATH_PACK` is below
            // its maximum, without taking it. The packer's release takes it.
            Op::MathLock => {
                m.push(Core::Math, MirOp::SemWaitFree { sem: SEM_MATH_PACK });
            }
            // `tile_regs_commit`: math has filled its `Dst` section.
            Op::MathUnlock => {
                m.push(Core::Math, MirOp::SemPost { sem: SEM_MATH_PACK });
            }
            // `tile_regs_wait`: wait for math, but the get is the release.
            Op::PackLock => {
                m.push(
                    Core::Pack,
                    MirOp::SemWaitNoGet {
                        sem: SEM_MATH_PACK,
                        before: 0,
                    },
                );
            }
            // `tile_regs_release`: hand `Dst` back to math. **The wait is
            // still missing.** tt-metal's `_llk_pack_dest_section_done_` first
            // issues `TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK)` --
            // "wait for pack to finish" (`llk_pack_common.h:66-70`) -- because
            // the `PACR`s are asynchronous and the `SEMGET` alone releases the
            // section while the packer is still reading it. A `WaitPacker`
            // before the get compiles and is neutral on the ring fixture but
            // is not encoded on the Quasar pack path, so it is not emitted
            // here yet.
            Op::PackUnlock => {
                // tt-metal's `_llk_pack_dest_section_done_` waits for the
                // packer to finish before its `SEMGET` ("wait for pack to
                // finish", `llk_pack_common.h:66-70`): the `PACR`s are
                // asynchronous, so the get alone hands the section back while
                // the packer may still be reading `Dst`. The Quasar pack path
                // has no `WaitPacker` encoding yet, so the
                // Blackhole form carries it.
                if target == Target::Blackhole {
                    m.push(Core::Pack, MirOp::WaitPacker);
                }
                m.push(Core::Pack, MirOp::SemGet { sem: SEM_MATH_PACK });
            }
            Op::EndCompute => {
                mover = Some(Core::Writer);
                continue;
            }
            Op::Shape(_) => continue,
            // The cb operations `add_movers` placed: a consumer waits for a
            // page and releases it, a producer reserves one and publishes it.
            // The core is the one that does it — the unpacker and the packer in
            // the compute cb, the movers in their own segments.
            Op::Wait { cb, n } | Op::Pop { cb, n } => {
                let cb = cb_id(
                    *plan
                        .cb
                        .get(&cb)
                        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?,
                );
                let op = if matches!(*op, Op::Wait { .. }) {
                    MirOp::CbWait { cb: cb, n }
                } else {
                    MirOp::CbPop { cb: cb, n }
                };
                let core = match mover {
                    Some(Core::Writer) => Core::Writer,
                    _ => Core::Unpack,
                };
                if matches!(op, MirOp::CbPop { .. }) && core == Core::Writer {
                    drain_niu(&mut m, core);
                }
                // A DONE count owed by an arrival a matmul waited for: the Pop
                // sits after the last use, so counting here runs after the
                // last unpack of this expand's pages. Only at the expand's
                // rate: the recorded nest is the arrival's, and a Pop in any
                // other nest would count the wrong number of DONEs for these
                // arrivals.
                if matches!(op, MirOp::CbPop { .. })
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
                    site_addr(&mut words, &mut scratch, done, sbase, SITE_DONE)?;
                    incr_word(&mut words, &mut scratch, done)?;
                    scratch.give(done);
                    scratch.give(sbase);
                    for op in words {
                        m.push(core, op);
                    }
                }
                m.push(core, op);
                continue;
            }
            Op::Reserve { cb, n } | Op::Push { cb, n } => {
                let cb = cb_id(
                    *plan
                        .cb
                        .get(&cb)
                        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?,
                );
                let op = if matches!(*op, Op::Reserve { .. }) {
                    MirOp::CbReserve { cb: cb, n }
                } else {
                    MirOp::CbPush { cb: cb, n }
                };
                let core = match mover {
                    Some(Core::Reader) => Core::Reader,
                    _ => Core::Pack,
                };
                if matches!(op, MirOp::CbPush { .. }) && core == Core::Reader {
                    drain_niu(&mut m, core);
                }
                m.push(core, op);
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
                if matches!(op, MirOp::CbPush { .. })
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
                        site_addr(&mut words, &mut pool, packed, sbase, SITE_PACKED)?;
                        incr_word(&mut words, &mut pool, packed)?;
                        pool.give(packed);
                        pool.give(sbase);
                    }
                    for op in words {
                        m.push(core, op);
                    }
                }
                continue;
            }
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape: access,
                span,
            } => {
                if strips.tails.contains(&at) {
                    continue;
                }
                if let Some(strip) = strips.heads.get(&at) {
                    if mover != Some(Core::Reader) {
                        eprintln!(
                            "libskamandros: {}: stripped copy {at} is outside the reader segment, but the mover is {mover:?}",
                            ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT
                        );
                        return Err(ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT);
                    }
                    strip_to(k, &plan, &param, &loops, &mut m, strip, access)?;
                    continue;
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
                        if let (Op::Cb { dtype, page, .. }, Some(cb)) =
                            (k.at(dst), plan.cb.get(&dst))
                        {
                            let (_, _, page_bytes) = crate::ir::unit_of(*page, *dtype)?;
                            let offset = k.const_i32(dst_offset).unwrap_or(0);
                            let page = if offset > 0 {
                                u32::try_from(offset)
                                    .ok()
                                    .and_then(|n| n.checked_mul(page_bytes))
                                    .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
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
                    copy_to(
                        k, &plan, &param, &loops, &mut m, core, at, dst, src, dst_offset,
                        src_offset, access, span,
                    )?;
                    if ordered {
                        drain_niu(&mut m, Core::Reader);
                    }
                }
                continue;
            }
            // A collective is a read-side move: it publishes a page the reader
            // segment filled. Anywhere else the program has no page to move.
            Op::Expand {
                src,
                offset,
                pages,
                span,
                from,
            } => {
                if mover != Some(Core::Reader) {
                    eprintln!(
                        "libskamandros: {}: expand {src} with page count %{pages} needs the reader segment, but the mover is {mover:?}",
                        ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT
                    );
                    return Err(ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT);
                }
                let site = *plan
                    .expand
                    .get(&at)
                    .ok_or_else(|| crate::status::internal_bug("lower: an expand has no site"))?;
                expand_to(
                    k,
                    &plan,
                    &param,
                    &loops,
                    &mut m,
                    site,
                    src,
                    offset,
                    pages,
                    span,
                    from,
                    &mut expand_arrival,
                    false,
                    packer_fill.contains(&site),
                )?;
                continue;
            }
            Op::ExpandPull {
                src,
                offset,
                pages,
                span,
                from,
            } => {
                if mover != Some(Core::Reader) {
                    eprintln!(
                        "libskamandros: {}: expand_pull {src} with page count %{pages} needs the reader segment, but the mover is {mover:?}",
                        ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT
                    );
                    return Err(ttStatus::TT_ERROR_COLLECTIVE_PLACEMENT);
                }
                let site = *plan.expand.get(&at).ok_or_else(|| {
                    crate::status::internal_bug("lower: an expand_pull has no site")
                })?;
                expand_to(
                    k,
                    &plan,
                    &param,
                    &loops,
                    &mut m,
                    site,
                    src,
                    offset,
                    pages,
                    span,
                    from,
                    &mut expand_arrival,
                    true,
                    packer_fill.contains(&site),
                )?;
                continue;
            }
            Op::Roll { src, by, .. } => {
                eprintln!(
                    "libskamandros: {}: roll {src} by {by:?} has no mover lowering",
                    ttStatus::TT_TODO_COLLECTIVE
                );
                return Err(ttStatus::TT_TODO_COLLECTIVE);
            }
            Op::Load {
                buffer,
                offset,
                shape: access,
                into,
            } => {
                // A seed writes an accumulator, not a value of its own: it
                // always lands in `Dst`, in the accumulator's own rows. A block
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
                        continue;
                    }
                    // A vector load no datapath op reads is the mover's lane
                    // bases: it reads one element per lane out of the page it just
                    // copied, so no `Dst` slot ever holds it. (The movers clone
                    // the load into their own segment to name that page, which
                    // is why a copy's index is a second such load.)
                    if !other_use.contains(&value) {
                        continue;
                    }
                }
                let dtype = match k.at(buffer) {
                    Op::Cb { dtype, .. } => *dtype,
                    _ => {
                        let _ = buffer;
                        eprintln!(
                            "libskamandros: {}: load buffer {buffer} is {:?}, not a cb",
                            ttStatus::TT_ERROR_NOT_A_BUFFER,
                            k.at(buffer)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                };
                let unit_shape = access_shape(access)?;
                // The page's shape is its layout. A narrow value that lands in
                // `Dst` names a page that holds the value itself, contiguous.
                // The FPU's broadcast is different: it reads `SrcB`'s row 0 (or
                // column 0) of each face straight out of a tile page, which is
                // tt-metal's operand layout, so a value that only an `Src`
                // reader consumes may name a part of a tile page.
                let page = match *k.at(buffer) {
                    Op::Cb { page, .. } => page,
                    _ => {
                        eprintln!(
                            "libskamandros: {}: load of {value} names buffer {buffer}, whose definition is {:?}, not a cb page",
                            ttStatus::TT_ERROR_NOT_A_BUFFER,
                            k.at(buffer)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                };
                // A value only an `Src` reader consumes never enters `Dst`: the
                // unpack goes straight into `SrcA`/`SrcB` at the op that reads
                // it, and this load only reserves the page.
                let lands_in_dst = seed.is_some()
                    || non_matmul_use.contains(&value)
                    || !matmul_use.contains(&value);
                let page_shape = unit_of(page, dtype)?.0;
                // A block is `m * n` tile pages, whatever it lands in.
                let block_on_tiles =
                    page_shape == RegShape::Tile && matches!(unit_shape, RegShape::Block { .. });
                // Which page a narrow unit may name follows its consumer
                // (`mover::page_of`). A row or column that lands in `Dst` is a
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
                            "libskamandros: {}: load {value} {access:?} has no page: a matmul reads it = {src_read}, it lands in Dst = {lands_in_dst}",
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
                // value that lands in `Dst` is one x-run of its own element count,
                // sixteen elements to a `Dst` row. A column has no lane layout
                // yet.
                if unit_shape == RegShape::Column && lands_in_dst {
                    let _ = (at, access);
                    eprintln!(
                        "libskamandros: {}: load {value} of column access {access:?} lands in Dst, which has no lane layout",
                        ttStatus::TT_TODO_ACCESS_SHAPE
                    );
                    return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                }
                if !matches!(unit_shape, RegShape::Tile | RegShape::Block { .. })
                    && lands_in_dst
                    && wide
                    && dtype == crate::ir::DType::Bf16
                {
                    // Widening is `MOVA2D`, and only its eight-row form is
                    // modeled (`MOVA2D` on `ttsim` takes eight rows), so a
                    // narrow bf16 row cannot be widened into a 32-bit `Dst`.
                    let _ = (at, access);
                    eprintln!(
                        "libskamandros: {}: load {value} {access:?} of {dtype:?} into a wide Dst: widening is MOVA2D, which is modeled only eight rows at a time",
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
                    let arrival = expand_arrival
                        .iter()
                        .position(|(c, _, _)| *c == cb)
                        .map(|pos| expand_arrival.remove(pos));
                    if arrival.is_none() && expanded_cbs.contains(&cb) {
                        eprintln!(
                            "libskamandros: {}: load {value} of expanded {cb:?} at loop depth {} found no expand arrival: every expand pairs with one load, so this load reads a page no expand delivered and emits no GOT wait or DONE count",
                            ttStatus::TT_INTERNAL_BUG,
                            loops.len()
                        );
                        return Err(ttStatus::TT_INTERNAL_BUG);
                    }
                    if let Some((_, site, nest)) = arrival.as_ref() {
                        arrival_wait(&mut m, *site, nest.len(), &mut compute_loop_at)?;
                    }
                    let mut scratch = Pool::new(&PAGE_POOL);
                    // The page this load names inside the cb's block: a reuse
                    // block keeps several pages live at once, so the unpacker
                    // cannot simply take the read pointer's page. It is
                    // tt-metal's `fifo_page_size * tile_index`, and the index
                    // may be a loop value.
                    let (page_offset, page_extra) = page_offset(
                        &mut m,
                        k,
                        &plan,
                        &param,
                        &loops,
                        Core::Unpack,
                        buffer,
                        offset,
                        access,
                        &mut scratch,
                    )?;
                    // A block is one unpack per tile: the pages after the
                    // first, each into its own `Dst` region. tt-metal reloads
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
                        if wide && dtype == crate::ir::DType::Bf16 {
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
                        site_addr(&mut words, &mut scratch, done, sbase, SITE_DONE)?;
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
            Op::Store {
                src,
                buffer,
                offset,
                shape: access,
                add,
            } => {
                // An accumulator is written in place in `Dst`, not packed: the
                // only form the verifier admits is a fill from a constant of
                // the accumulator's own dtype, and the SFPU writes it row by
                // row.
                if k.is_acc(buffer) {
                    // `+=` is the packer adding into a cb page; an accumulator
                    // is written in `Dst` by the SFPU, which has no accumulate
                    // form here.
                    if add {
                        let _ = (at, src);
                        eprintln!(
                            "libskamandros: {}: store += into accumulator {buffer} does not exist: an accumulator is filled from a constant in Dst, not accumulated",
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
                    // `llk_math_common.h:117-136`) clears the whole `Dst` or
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
                    let consecutive = regs
                        .iter()
                        .enumerate()
                        .all(|(i, reg)| u32::from(*reg) == u32::from(regs[0]) + i as u32);
                    let clear = if consecutive && regs.len() == slots as usize {
                        Some(MirOp::ZeroaccAll)
                    } else if consecutive && regs.len() == slots as usize / 2 {
                        Some(MirOp::ZeroaccHalf { reg: regs[0] })
                    } else {
                        None
                    };
                    match clear {
                        Some(op) => m.push(Core::Math, op),
                        None => {
                            m.push(
                                Core::Math,
                                MirOp::LaneConst {
                                    lreg: LReg(0),
                                    bits,
                                },
                            );
                            // An SFPU store covers a row pair (`SFPSTORE`
                            // refuses an odd row and writes two), the same step
                            // the datapath uses.
                            for reg in regs {
                                for row in (0..rows).step_by(2) {
                                    m.push(
                                        Core::Math,
                                        MirOp::Sfpstore {
                                            lreg: LReg(0),
                                            reg,
                                            at: row,
                                            dtype: acc_dtype,
                                        },
                                    );
                                }
                            }
                        }
                    }
                    let _ = (offset, src);
                    // An accumulator store never reads a CB page, but a page
                    // this instruction was the last reader of is released here
                    // exactly like the packed path's.
                    continue;
                }
                // `+=` is the packer's L1 accumulate: it adds the value in
                // `Dst` into the page. Only an accumulator is a defined value
                // for it; a store of anything else is an overwrite.
                if add && !k.is_acc(src) {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: store += from {src} ({:?}), which is not an accumulator; only the packer's accumulated store writes a Dst value into L1",
                        ttStatus::TT_TODO_ACC_STORE,
                        k.at(src)
                    );
                    return Err(ttStatus::TT_TODO_ACC_STORE);
                }
                let dtype = match k.at(buffer) {
                    Op::Cb { dtype, .. } => *dtype,
                    _ => {
                        let _ = buffer;
                        eprintln!(
                            "libskamandros: {}: store buffer {buffer} is {:?}, not a cb",
                            ttStatus::TT_ERROR_NOT_A_BUFFER,
                            k.at(buffer)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                };
                let unit_shape = access_shape(access)?;
                // The page's shape is its layout, as on the load side.
                let page = match *k.at(buffer) {
                    Op::Cb { page, .. } => page,
                    _ => {
                        eprintln!(
                            "libskamandros: {}: store of {value} names buffer {buffer}, whose definition is {:?}, not a cb page",
                            ttStatus::TT_ERROR_NOT_A_BUFFER,
                            k.at(buffer)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                };
                // A block accumulator spills as its `m * n` pages: one pack
                // per tile, the cb's circular-buffer operation stated by the buffer's `block`.
                // tt-metal's `interm0`/`out_dfb` band is written the same way
                // (`pack_tile` per tile of `out_subblock_num_tiles`).
                // A cb's page is one unit; a block access names `m * n` of
                // them, so a block stores into tile pages whatever the cb's
                // own page shape.
                let (bm, bn) = unit_shape.tiles();
                let block = matches!(unit_shape, RegShape::Block { .. });
                if unit_of(page, dtype)?.0 != unit_shape
                    && !(block && unit_of(page, dtype)?.0 == RegShape::Tile)
                {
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
                    eprintln!(
                        "libskamandros: {}: store of {value} with column access {access:?} has no pack run",
                        ttStatus::TT_TODO_ACCESS_SHAPE
                    );
                    return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                }
                // A narrow value is packed as its own rows: the packer's
                // `SETADCX` run is sixteen elements and the row mask names the
                // two `Dst` rows the value occupies.
                let rows = rows_of(unit_shape, at)?;
                let cb = cb_id(plan.cb.get(&buffer).copied().ok_or_else(|| {
                    let _ = buffer;
                    ttStatus::TT_ERROR_BUFFER_NOT_PLACED
                })?);
                // The cb's `reserve`/`push` are the ops `add_movers` placed
                // around this store. The `Dst` semaphore is `reg_sync`'s: the
                // math thread has published the section and the packer reads it
                // here.
                // The page the store names inside the cb's block: the
                // packer's base is the write pointer, and a block's pages are
                // contiguous from it, exactly as the unpacker's read side is.
                let mut scratch = Pool::new(&PAGE_POOL);
                let (page_offset, page_extra) = page_offset(
                    &mut m,
                    k,
                    &plan,
                    &param,
                    &loops,
                    Core::Pack,
                    buffer,
                    offset,
                    access,
                    &mut scratch,
                )?;
                m.push(
                    Core::Pack,
                    MirOp::SetPackConfig {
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
                    m.push(
                        Core::Pack,
                        MirOp::SetPackOffset {
                            reg: regs[usize::from(t as u16)],
                            at: 0,
                        },
                    );
                    if t == 0 {
                        push_pack_base(&mut m, cb, po, pe)?;
                        if bm * bn > 1 {
                            // The next tile's page is one page past this one:
                            // the staged destination (`BASE_GPR`) advances in
                            // the Tensix GPR file instead of the address being
                            // rebuilt (tt-metal's `ADDDMAREG` walk). The stride
                            // lives in its own GPR, one page in 16-byte units.
                            m.push(
                                Core::Pack,
                                MirOp::Li {
                                    reg: reg::T2,
                                    value: page_bytes / 16,
                                },
                            );
                            m.push(
                                Core::Pack,
                                MirOp::SetDmaReg {
                                    value: reg::T2,
                                    target: PACK_STRIDE_GPR,
                                    high: false,
                                },
                            );
                        }
                    } else {
                        push_pack_base_next(&mut m)?;
                    }
                    m.push(Core::Pack, MirOp::PackRows { rows, last: true });
                }
            }
            Op::FillCb { cb, value } => {
                let (dtype, page) = match *k.at(cb) {
                    Op::Cb { dtype, page, .. } => (dtype, page),
                    _ => {
                        eprintln!(
                            "libskamandros: {}: fill cb {cb} is {:?}, not a cb",
                            ttStatus::TT_ERROR_NOT_A_BUFFER,
                            k.at(cb)
                        );
                        return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
                    }
                };
                let bits = match *k.at(value) {
                    Op::Const {
                        bits, dtype: from, ..
                    } if from == dtype => bits,
                    _ => {
                        eprintln!(
                            "libskamandros: {}: fill of cb {cb} from {value}: {:?} is not a const of the page dtype {dtype:?}",
                            ttStatus::TT_ERROR_FILL_VALUE,
                            k.at(value)
                        );
                        return Err(ttStatus::TT_ERROR_FILL_VALUE);
                    }
                };
                // The page is one tile: the fill writes every `Dst` row and the
                // packer drains the whole region into it.
                let fill = cb_id(plan.cb.get(&cb).copied().ok_or_else(|| {
                    let _ = cb;
                    ttStatus::TT_ERROR_BUFFER_NOT_PLACED
                })?);
                let reg = dst_reg(alloc, at)?;
                // The fill's `reserve`/`push` are placed by `sync_cbs` around
                // this op, and the `Dst` semaphore by `lock_dst`.
                m.push(
                    Core::Math,
                    MirOp::LaneConst {
                        lreg: LReg(0),
                        bits: lane_image(dtype, bits),
                    },
                );
                for row in (0..DST_ROWS).step_by(2) {
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: LReg(0),
                            reg,
                            at: row,
                            dtype: storage(dtype),
                        },
                    );
                }
                m.push(
                    Core::Pack,
                    MirOp::SetPackConfig {
                        dtype,
                        mask: PackMask::None,
                        l1_acc: false,
                    },
                );
                m.push(Core::Pack, MirOp::SetPackOffset { reg, at: 0 });
                push_pack_base(&mut m, fill, 0, None)?;
                m.push(
                    Core::Pack,
                    MirOp::PackRows {
                        rows: DST_ROWS,
                        last: true,
                    },
                );
                let _ = page;
            }
            Op::Cast { src, dtype } => {
                // `tf32` is a `Src` view of `f32` bits: neither direction
                // changes the `Dst` element, so there is nothing to emit.
                if crate::ir::tf32_cast_is_alias(k.dtype(src), dtype) {
                    continue;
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
                let lane = |dtype: crate::ir::DType| {
                    if dtype == crate::ir::DType::Bf16 {
                        crate::ir::DType::F32
                    } else {
                        dtype
                    }
                };
                for row in rows {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: la,
                            reg: s,
                            at: row,
                            dtype: storage(from),
                        },
                    );
                    for op in cast_lanes(lane(from), lane(dtype), la, ld, LReg(2))? {
                        m.push(Core::Math, op);
                    }
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: ld,
                            reg: out,
                            at: row,
                            dtype: storage(dtype),
                        },
                    );
                }
            }
            // A bitcast is resolved, not lowered: every reader reads the source.
            Op::Bitcast { .. } => {}
            Op::Unary { op, a } => {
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
                    continue;
                }
                if op == UOp::Rsqrt {
                    let mut body = Vec::new();
                    rsqrt_body(&mut body, src, out, &rows, la, dtype)?;
                    for op in body {
                        m.push(Core::Math, op);
                    }
                    continue;
                }
                if op == UOp::Log2 {
                    let mut body = Vec::new();
                    log2_body(&mut body, src, out, &rows, la, dtype);
                    for op in body {
                        m.push(Core::Math, op);
                    }
                    continue;
                }
                if op == UOp::Sin || op == UOp::Cos {
                    let mut body = Vec::new();
                    sin_cos_body(&mut body, src, out, &rows, la, op == UOp::Cos, dtype)?;
                    for op in body {
                        m.push(Core::Math, op);
                    }
                    continue;
                }
                if op == UOp::Reciprocal {
                    // One Newton step per element width: a bf16 value carries
                    // seven mantissa bits, so the quadratic estimate needs one.
                    let steps = usize::from(k.dtype(a) != crate::ir::DType::Bf16) + 1;
                    let mut body = Vec::new();
                    reciprocal_body(&mut body, src, out, &rows, la, steps, dtype);
                    for op in body {
                        m.push(Core::Math, op);
                    }
                    continue;
                }
                let sfp = unary(op, at)?;
                for row in rows {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: la,
                            reg: src,
                            at: row,
                            dtype,
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::UnarySfp {
                            op: sfp,
                            a: la,
                            d: ld,
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: ld,
                            reg: out,
                            at: row,
                            dtype,
                        },
                    );
                }
            }
            Op::AccBinary { op, acc, x } => {
                // tt-metal's `binary_max_tile(reg, prev, reg)` in place: the
                // accumulator's own `Dst` rows are read, maxed and written
                // (`compute_common.hpp:255-303`,
                // `binary_max_min.h:126` → `calculate_binary_max_min`).
                if k.shape(acc) != k.shape(x) {
                    eprintln!(
                        "libskamandros: in-place {op:?} of {acc}:{:?} and {x}:{:?} needs the same shape",
                        k.shape(acc),
                        k.shape(x)
                    );
                    return Err(ttStatus::TT_ERROR_BINARY_OPERANDS);
                }
                if !matches!(k.dtype(acc), DType::F32 | DType::Bf16)
                    || !matches!(k.dtype(x), DType::F32 | DType::Bf16)
                {
                    eprintln!(
                        "libskamandros: in-place {op:?} takes f32/bf16 lanes, got {:?}/{:?}",
                        k.dtype(acc),
                        k.dtype(x)
                    );
                    return Err(ttStatus::TT_ERROR_DATAPATH_DTYPE);
                }
                let rows = sfp_rows(k.shape(acc), at)?;
                let out = dst_reg(alloc, owner(k, acc))?;
                let src = dst_reg(alloc, owner(k, x))?;
                let (la, ld) = alloc.lreg[&owner(k, acc)];
                let lb = LReg(2);
                let dtype = storage(k.dtype(acc));
                for row in rows {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: la,
                            reg: out,
                            at: row,
                            dtype,
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: lb,
                            reg: src,
                            at: row,
                            dtype,
                        },
                    );
                    let mut body = Vec::new();
                    if op == BOp::Max {
                        sfp_max(&mut body, la, lb, ld);
                    } else {
                        sfp_min(&mut body, la, lb, ld);
                    }
                    for op in body {
                        m.push(Core::Math, op);
                    }
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: ld,
                            reg: out,
                            at: row,
                            dtype,
                        },
                    );
                }
            }
            Op::Binary { op, a, b } => {
                // A scalar constant operand is a lane immediate, not a tile:
                // every coefficient and mask `src/unfold.rs` writes is a
                // literal, and a lane load is two instructions where a filled
                // tile would be a `Dst` slot and a sweep. Any other scalar
                // (an index expression) still has no lane and is refused.
                let ca = scalar_const(k, a);
                let cb = scalar_const(k, b);
                // A scalar launch argument has no immediate: it is a page the
                // reader filled, staged in `Dst`, so it takes the lane path
                // like any other scalar operand -- every row reads the same
                // `Dst` element, which is the broadcast. A staged computed scalar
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
                    if !matches!(k.dtype(a), DType::F32 | DType::Tf32 | DType::Bf16)
                        || !matches!(k.dtype(b), DType::F32 | DType::Tf32 | DType::Bf16)
                    {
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
                            eprintln!(
                                "libskamandros: {}: a broadcast with a row-run operand has no Src page",
                                ttStatus::TT_TODO_ACCESS_SHAPE
                            );
                            return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
                        }
                        RegShape::Tile | RegShape::Block { .. } => {
                            return Err(crate::status::internal_bug(
                                "lower: a broadcast with two tile operands",
                            ));
                        }
                    };
                    let target = m.target;
                    fpu_broadcast(
                        &mut m, k, &plan, alloc, &acc_mask, &param, &loops, value, op, tile,
                        narrow, bcast, at, target,
                    )?;
                    // A page whose last reader this broadcast was is released
                    // here; `continue` skips the common block below.
                    continue;
                }
                let shape = if k.shape(a) == RegShape::Scalar {
                    k.shape(b)
                } else {
                    k.shape(a)
                };
                let dtype = match k.dtype(a) {
                    // bf16 runs the same lane ops as f32: in 16-bit mode the
                    // SFPU widens on load and the store truncates, so each op
                    // lands at bf16 precision; in 32-bit mode the value is the
                    // f32 it widens to and the packer rounds at the buffer.
                    crate::ir::DType::F32 | crate::ir::DType::Bf16 => storage(k.dtype(a)),
                    // The bit and shift ops are raw 32-bit words, and the
                    // comparisons order sign-magnitude, which an `i32` lane is
                    // only where its element is non-negative (the integer-
                    // comparison gap (`TODO.md` records). The unfold's
                    // `!= 0` tests a masked 0/1, so that is exact.
                    crate::ir::DType::I32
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
                        crate::ir::DType::I32
                    }
                    // A bool lane is `-1`/`0`, so the bitwise and/or *is* the
                    // logical one (this is what zyx's `tt_sfp_integer` does for
                    // `BOp::And`/`Or` too).
                    crate::ir::DType::Bool if matches!(op, BOp::And | BOp::Or) => {
                        crate::ir::DType::Bool
                    }
                    other => {
                        let _ = (op, other);
                        eprintln!(
                            "libskamandros: {}: binary {op:?} on {other:?} has no lane dtype",
                            ttStatus::TT_TODO_BINARY_DTYPE
                        );
                        return Err(ttStatus::TT_TODO_BINARY_DTYPE);
                    }
                };
                let rows = sfp_rows(shape, at)?;
                let out = dst_reg(alloc, owner(k, value))?;
                let (la, ld) = alloc.lreg[&owner(k, value)];
                let lb = LReg(2);
                // A comparison writes `-1`/`0` lanes, so its result is stored in
                // the integer format; everything else keeps the operands'.
                let out_dtype = if matches!(
                    op,
                    BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq
                ) {
                    storage(crate::ir::DType::Bool)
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
                // 0 while a `Dst`-homed operand reads its own row.
                let staged_a = plan.staged_scalar.contains_key(&a);
                let staged_b = plan.staged_scalar.contains_key(&b);
                if op == BOp::Mod {
                    for &row in &rows {
                        match ca {
                            Some(bits) => m.push(
                                Core::Math,
                                MirOp::LaneConst {
                                    lreg: LReg(0),
                                    bits,
                                },
                            ),
                            None => m.push(
                                Core::Math,
                                MirOp::Sfpload {
                                    lreg: LReg(0),
                                    reg: dst_reg(alloc, owner(k, a))?,
                                    at: if staged_a { 0 } else { row },
                                    dtype,
                                },
                            ),
                        }
                        match cb {
                            Some(bits) => m.push(
                                Core::Math,
                                MirOp::LaneConst {
                                    lreg: LReg(1),
                                    bits,
                                },
                            ),
                            None => m.push(
                                Core::Math,
                                MirOp::Sfpload {
                                    lreg: LReg(1),
                                    reg: dst_reg(alloc, owner(k, b))?,
                                    at: if staged_b { 0 } else { row },
                                    dtype,
                                },
                            ),
                        }
                        let mut body = Vec::new();
                        mod_body(&mut body);
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        m.push(
                            Core::Math,
                            MirOp::Sfpstore {
                                lreg: LReg(3),
                                reg: out,
                                at: row,
                                dtype: out_dtype,
                            },
                        );
                    }
                    continue;
                }
                // `i32` multiply: tt-metal's `mul_int32`
                // (`ckernel_sfpu_mul_int32.h`, the `DISABLE_SFPLOADMACRO`
                // arm), whose comment gives the decomposition: the low and
                // high 23-bit products plus the two cross terms with the
                // operands' `>> 23`, assembled at bit 23.
                if op == BOp::Mul && k.dtype(a) == crate::ir::DType::I32 {
                    for &row in &rows {
                        match ca {
                            Some(bits) => m.push(
                                Core::Math,
                                MirOp::LaneConst {
                                    lreg: LReg(0),
                                    bits,
                                },
                            ),
                            None => m.push(
                                Core::Math,
                                MirOp::Sfpload {
                                    lreg: LReg(0),
                                    reg: dst_reg(alloc, owner(k, a))?,
                                    at: if staged_a { 0 } else { row },
                                    dtype,
                                },
                            ),
                        }
                        match cb {
                            Some(bits) => m.push(
                                Core::Math,
                                MirOp::LaneConst {
                                    lreg: LReg(2),
                                    bits,
                                },
                            ),
                            None => m.push(
                                Core::Math,
                                MirOp::Sfpload {
                                    lreg: LReg(2),
                                    reg: dst_reg(alloc, owner(k, b))?,
                                    at: if staged_b { 0 } else { row },
                                    dtype,
                                },
                            ),
                        }
                        let mut body = Vec::new();
                        mul_int_body(&mut body);
                        for op in body {
                            m.push(Core::Math, op);
                        }
                        m.push(
                            Core::Math,
                            MirOp::Sfpstore {
                                lreg: LReg(4),
                                reg: out,
                                at: row,
                                dtype: out_dtype,
                            },
                        );
                    }
                    continue;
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
                    m.push(Core::Math, MirOp::LaneConst { lreg: la, bits });
                }
                if staged_a {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: la,
                            reg: dst_reg(alloc, owner(k, a))?,
                            at: 0,
                            dtype,
                        },
                    );
                }
                if let Some(bits) = cb
                    && !reload_amount
                {
                    m.push(Core::Math, MirOp::LaneConst { lreg: lb, bits });
                }
                if staged_b && !reload_amount {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: lb,
                            reg: dst_reg(alloc, owner(k, b))?,
                            at: 0,
                            dtype,
                        },
                    );
                }
                for row in rows {
                    if ca.is_none() && !staged_a {
                        m.push(
                            Core::Math,
                            MirOp::Sfpload {
                                lreg: la,
                                reg: dst_reg(alloc, owner(k, a))?,
                                at: row,
                                dtype,
                            },
                        );
                    }
                    if cb.is_none() && (!staged_b || reload_amount) {
                        m.push(
                            Core::Math,
                            MirOp::Sfpload {
                                lreg: lb,
                                reg: dst_reg(alloc, owner(k, b))?,
                                at: if staged_b { 0 } else { row },
                                dtype,
                            },
                        );
                    } else if reload_amount {
                        m.push(
                            Core::Math,
                            MirOp::LaneConst {
                                lreg: lb,
                                bits: match cb {
                                    Some(bits) => bits,
                                    None => {
                                        return Err(crate::status::internal_bug(
                                            "lower: a re-loaded shift amount is not a constant",
                                        ));
                                    }
                                },
                            },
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
                            sfp_gt(&mut cmp, la, lb, LReg(3));
                            sfp_lt(&mut cmp, la, lb, LReg(4));
                            for op in cmp {
                                m.push(Core::Math, op);
                            }
                            m.push(
                                Core::Math,
                                MirOp::BinarySfp {
                                    op: BinarySfpOp::BitOr,
                                    a: LReg(3),
                                    b: LReg(4),
                                    d: ld,
                                },
                            );
                            if matches!(op, BOp::Eq) {
                                m.push(
                                    Core::Math,
                                    MirOp::UnarySfp {
                                        op: UnarySfpOp::BitNot,
                                        a: ld,
                                        d: ld,
                                    },
                                );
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
                            MirOp::BinarySfp {
                                // An `i32` lane is a raw 32-bit word, so its add and
                                // subtract are the integer instruction rather than
                                // `SFPMAD`'s float ones.
                                op: if k.dtype(a) == crate::ir::DType::I32 {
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
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: ld,
                            reg: out,
                            at: row,
                            dtype: out_dtype,
                        },
                    );
                }
            }
            // `%y = transpose %x`: tt-metal's `transpose_dest_32b<true>`. The
            // tile is first moved into the destination `Dst` slot (the transpose
            // works in place), then the math thread runs tt-metal's hi/lo
            // half sequence: each 16-bit half is moved from `Dst` into `SrcB`,
            // transposed there by `TRNSPSRCB`, and written back into its
            // transposed face. The SrcA format/FP32 switches are the ones
            // tt-metal uses to keep the two halves apart (Blackhole issue #449).
            Op::Transpose { src } => {
                let shape = k.shape(src);
                if shape != RegShape::Tile {
                    let _ = (at, shape);
                    eprintln!(
                        "libskamandros: {}: transpose {src} has shape {shape:?}, but only a tile transposes",
                        ttStatus::TT_ERROR_TRANSPOSE_OPERAND
                    );
                    return Err(ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
                }
                let dtype = k.dtype(src);
                let out = dst_reg(alloc, owner(k, value))?;
                // The page the tile comes from: a `load`'s own, or the
                // compiler's staged copy of a computed value.
                let mut scratch = Pool::new(&SCRATCH);
                let (cb, staged, page, page_extra) = fpu_page(
                    &mut m,
                    k,
                    &plan,
                    &param,
                    &loops,
                    src,
                    at,
                    ttStatus::TT_ERROR_TRANSPOSE_OPERAND,
                    &mut scratch,
                )?;
                if staged {
                    stage(&mut m, k, alloc, &acc_mask, src, cb)?;
                    m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
                }
                // tt-metal's `transpose_tile` has two paths. A 32-bit `Dst`
                // unpacks the page face-transposed into `Dst` and runs
                // `transpose_dest_32b<false>` on the math thread; a 16-bit
                // source (`bf16` here, which skamandros's unpacker cannot
                // convert to a 32-bit `Dst`) does the whole transpose on the
                // unpacker with `transpose_of_faces` and
                // `within_face_16x16_transpose`, then datacopies the result.
                if dtype == crate::ir::DType::F32 {
                    // tt-metal's 32-bit arm, `transpose_tile`
                    // (`hw/inc/api/compute/transpose.h:129-134`):
                    // `llk_unpack_A<..., UnpackToDestEn>(transpose_of_faces=true,
                    // within_face_16x16_transpose=false)`
                    // (`llk_unpack_A.h:118,132-140`) unpacks the four faces
                    // into `Dst` in the transposed face order, the dummy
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
                    // carries it to the `Dst` bank).
                    let face_bytes = dtype.bytes() * 256;
                    m.push(Core::Unpack, MirOp::Setdst { reg: out });
                    for (src_face, dst_face) in [(0u32, 0u32), (2, 1), (1, 2), (3, 3)] {
                        m.push(
                            Core::Unpack,
                            MirOp::Setadczw {
                                w0: None,
                                w1: None,
                                u0: true,
                                u1: false,
                                z0: Some(0),
                                z1: Some(dst_face),
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::Setadcx {
                                unit: 0,
                                first: 0,
                                count: 256,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::UnpackConfig {
                                unit: 0,
                                to_src: false,
                                dtype,
                                haloize: false,
                                add_dest_cntr: true,
                                ch1_z_stride: face_bytes,
                            },
                        );
                        push_unpack_base(&mut m, cb, 0, page + src_face * face_bytes, page_extra)?;
                        m.push(
                            Core::Unpack,
                            MirOp::Unpacr {
                                unit: 0,
                                count: 256,
                                flip: false,
                                addr_mode: 0,
                            },
                        );
                    }
                    // `_llk_unpack_set_srcb_dummy_valid_`
                    // (`llk_unpack_common.h:339`): both banks are published
                    // valid (zerosrc), because `transpose_dst` reads `SrcB`
                    // and `SrcA` and no unpack filled either.
                    m.push(Core::Unpack, MirOp::UnpacrNopSetDvalid { unit: 1 });
                    m.push(Core::Unpack, MirOp::UnpacrNopSetDvalid { unit: 0 });
                    transpose_dst(&mut m, out)?;
                } else if dtype == crate::ir::DType::Bf16 {
                    // A bf16 page cannot enter a 32-bit `Dst` through the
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
                    for (i, (src_face, dst_face)) in [(0u32, 0u32), (2, 1), (1, 2), (3, 3)]
                        .into_iter()
                        .enumerate()
                    {
                        m.push(
                            Core::Unpack,
                            MirOp::Setadczw {
                                w0: None,
                                w1: None,
                                u0: true,
                                u1: false,
                                z0: Some(0),
                                z1: Some(dst_face),
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::UnpackConfig {
                                unit: 0,
                                to_src: true,
                                dtype,
                                haloize: true,
                                add_dest_cntr: true,
                                ch1_z_stride: face_bytes,
                            },
                        );
                        push_unpack_base(&mut m, cb, 0, page + src_face * face_bytes, page_extra)?;
                        m.push(
                            Core::Unpack,
                            MirOp::Unpacr {
                                unit: 0,
                                count: 256,
                                flip: i == 3,
                                addr_mode: 0,
                            },
                        );
                    }
                    m.push(
                        Core::Math,
                        MirOp::Setrwc {
                            src_a: 0,
                            src_b: 0,
                            dst: 0,
                            flip_src_a: false,
                            flip_src_b: false,
                            dst_cr: false,
                        },
                    );
                    // The band loop is tt-metal's datacopy MOP:
                    // `eltwise_unary_configure_addrmod` programs `ADDR_MOD_2`
                    // with `srca incr 8` / `dest incr 8` for `A2D`, and the MOP
                    // runs `MOVA2D(..., 0, ADDR_MOD_2, MOV_8_ROWS, 0)`, feeding
                    // the band index through the counters. It has to be slot 2:
                    // slot 0 is left as it is because `SFPSTORE` (and the other
                    // `SFPU` ops) carry `AddrMod=0`, so an increment parked there
                    // walks a *later* op's `Dst` address -- the accumulator fill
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
                        m.push(
                            Core::Math,
                            MirOp::Mova2d {
                                use_dst32b_lo: false,
                                src_row: 0,
                                addr_mod: 2,
                                move8_rows: true,
                                reg: out,
                                at: 0,
                            },
                        );
                    }
                    m.push(
                        Core::Math,
                        MirOp::Setrwc {
                            src_a: 0,
                            src_b: 0,
                            dst: 0,
                            flip_src_a: true,
                            flip_src_b: false,
                            dst_cr: false,
                        },
                    );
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
                    m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
                }
            }
            Op::Select {
                cond,
                if_true,
                if_false,
            } => {
                let shape = k.shape(if_true);
                let rows = sfp_rows(shape, at)?;
                let sc = dst_reg(alloc, owner(k, cond))?;
                let st = dst_reg(alloc, owner(k, if_true))?;
                let sf = dst_reg(alloc, owner(k, if_false))?;
                let out = dst_reg(alloc, owner(k, value))?;
                let ld = alloc.lreg[&owner(k, value)].1;
                let lc = LReg(3);
                let lt = LReg(0);
                let lf = LReg(2);
                if k.dtype(cond) != crate::ir::DType::Bool {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: select {value} has condition {cond} of {:?}, not bool",
                        ttStatus::TT_ERROR_CONDITION_NOT_BOOL,
                        k.dtype(cond)
                    );
                    return Err(ttStatus::TT_ERROR_CONDITION_NOT_BOOL);
                }
                for row in rows {
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: lc,
                            reg: sc,
                            at: row,
                            dtype: storage(crate::ir::DType::Bool),
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: lt,
                            reg: st,
                            at: row,
                            dtype: storage(k.dtype(if_true)),
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::Sfpload {
                            lreg: lf,
                            reg: sf,
                            at: row,
                            dtype: storage(k.dtype(if_false)),
                        },
                    );
                    let mut pick = Vec::new();
                    sfp_select(&mut pick, lc, lt, lf, ld);
                    for op in pick {
                        m.push(Core::Math, op);
                    }
                    m.push(
                        Core::Math,
                        MirOp::Sfpstore {
                            lreg: ld,
                            reg: out,
                            at: row,
                            dtype: storage(k.dtype(value)),
                        },
                    );
                }
            }
            // `sum row` is the Matrix Unit's `x @ scaler`: tt-metal's
            // `ReduceDim::ROW` with `PoolType::SUM` is a matmul against the
            // scaler's column of ones, not a pool instruction, so it shares
            // this sequence.
            Op::Matmul { .. } | Op::Sum { .. }
                if matches!(*op, Op::Matmul { .. })
                    || reduce_dim == Some(crate::ir::ReduceDim::Row) =>
            {
                let (acc, a, b, b_transpose) = match *op {
                    Op::Matmul {
                        acc,
                        a,
                        b,
                        b_transpose,
                    } => (acc, a, b, b_transpose),
                    Op::Sum { acc, x, s } => (acc, x, s, false),
                    _ => {
                        return Err(crate::status::internal_bug(
                            "lower: the matmul/sum-row arm matched another op",
                        ));
                    }
                };
                if !k.is_acc(acc) {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: matmul accumulator {acc} is {:?}, not an acc",
                        ttStatus::TT_ERROR_MATMUL_ACC,
                        k.kind_name(acc)
                    );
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
                    || ((dt_a == crate::ir::DType::Tf32 || dt_b == crate::ir::DType::Tf32)
                        && dtype == crate::ir::DType::Bf16)
                {
                    let _ = (at, dt_a, dt_b, dtype);
                    eprintln!(
                        "libskamandros: {}: matmul {a}:{dt_a:?} x {b}:{dt_b:?} into {acc}:{dtype:?}: operands must be floats and a tf32 operand needs a 32-bit accumulator",
                        ttStatus::TT_ERROR_MATMUL_DTYPE
                    );
                    return Err(ttStatus::TT_ERROR_MATMUL_DTYPE);
                }
                // The accumulator is the `Dst` width; a `bf16` accumulator in a
                // module whose bank is 32-bit would accumulate in FP32 instead.
                if dtype == crate::ir::DType::Bf16 && wide {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: matmul accumulator {acc} is bf16 in a module whose Dst bank is 32-bit",
                        ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE
                    );
                    return Err(ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE);
                }
                // Both operands' run-time page indices are live together, so
                // they come from one pool and land in distinct registers.
                let mut scratch = Pool::new(&SCRATCH);
                let (cb_a, stage_a, page_a, extra_a) = fpu_page(
                    &mut m,
                    k,
                    &plan,
                    &param,
                    &loops,
                    a,
                    at,
                    ttStatus::TT_ERROR_MATMUL_OPERAND,
                    &mut scratch,
                )?;
                let (cb_b, stage_b, page_b, extra_b) = fpu_page(
                    &mut m,
                    k,
                    &plan,
                    &param,
                    &loops,
                    b,
                    at,
                    ttStatus::TT_ERROR_MATMUL_OPERAND,
                    &mut scratch,
                )?;
                // A computed operand has no page: the compiler packs it into its
                // own and the Matrix Unit reads that.
                if stage_a {
                    stage(&mut m, k, alloc, &acc_mask, a, cb_a)?;
                }
                if stage_b {
                    stage(&mut m, k, alloc, &acc_mask, b, cb_b)?;
                }
                // Expand arrivals these operands deliver: a Dst load already
                // took the ones it unpacks itself, so anything still pending
                // here feeds the Matrix Unit straight from the cb. The first
                // unpack of the arrived pages waits for the arrival first
                // (the load arm's shape, on the same core); the DONE count
                // stays owed until the cb's Pop, which sits after the last
                // use, paced by the arrival's own nest — so one expand
                // counts exactly once however many matmuls read the block,
                // wherever the first of them runs.
                for cb in [cb_a, cb_b] {
                    if let Some(pos) = expand_arrival.iter().position(|(c, _, _)| *c == cb) {
                        let (_, site, nest) = expand_arrival.remove(pos);
                        // The wait runs at the arrival's own rate; what is
                        // still owed here is the DONE count, paid at the Pop
                        // after the last read.
                        arrival_wait(&mut m, site, nest.len(), &mut compute_loop_at)?;
                        expand_done_owed.push((cb, site, nest));
                    }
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
                    eprintln!(
                        "libskamandros: {}: matmulT {b} is a {b_k}x{b_n} block; only a single-tile transpose is written",
                        ttStatus::TT_TODO_MATMUL
                    );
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
                // `Dst` counters are one per program, not per tile: tt-metal
                // writes them in `_llk_math_matmul_init_`
                // (`llk_math_matmul.h:866`), so the tile body carries only
                // its unpacks and its products.
                // The per-face path writes its own address modifiers inside
                // the tile; the MOP's are tt-metal's init-time table.
                let programmed = m.ops.iter().any(|(c, op)| {
                    *c == Core::Unpack && matches!(op, MirOp::Replay { index: 0, .. })
                });
                // The address modifiers are a per-block state, written here
                // and not at the program's head: an eltwise or lane op between
                // the head and this matmul programs the same `ADDR_MOD`
                // counters, and the head-written table would be its values by
                // the time the `MOP` expanded (measured: `src_a_row=8` from
                // the broadcast's `SrcA` step). tt-metal writes the table in
                // `_llk_math_matmul_init_`, once per block, immediately before
                // it (`llk_math_matmul.h:866`).
                matmul_config(&mut m, b_transpose, dt_a.is_packed() && dt_b.is_packed())?;
                if matmul_mop() && !programmed {
                    // The two templates are programmed once, at the head of
                    // the program, and never inside a loop again: `MopCfg` is
                    // write-only state the expander samples during an
                    // expansion, and a write that lands inside a loop can
                    // arrive while the previous tile's `MOP` is expanding
                    // (`MOPExpander.md`, "Configuration"). tt-metal's own init
                    // is per block, before the k loop
                    // (`llk_unpack_AB_matmul.h:285`, `llk_math_matmul.h:866`).
                    let start = m.ops.len();
                    let lofi = dt_a.is_packed() && dt_b.is_packed();
                    let phases = matmul_fidelity_phases(dt_a, dt_b);
                    matmul_configure_mop(&mut m, b_transpose, lofi, phases)?;
                    let tile_units = cb_page_bytes(&m, cb_b)? / 16;
                    matmul_configure_unpack_mop(&mut m, tile_units)?;
                    let cfg: Vec<_> = m.ops.drain(start..).collect();
                    m.ops.splice(0..0, cfg);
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
                // per k step, not one per output tile. The replay's Dst rows
                // are relative to the tile's base, so the accumulator's tiles
                // have to be consecutive `Dst` slots (they are, for a block:
                // the MOP tile body addresses `base + relative row`).
                let reuse_a = n_tiles >= m_tiles;
                let contiguous_acc = acc_regs
                    .windows(2)
                    .all(|w| w[0].0 + 1 == w[1].0);
                let block_mop = matmul_mop()
                    && reuse_a
                    && !b_transpose
                    && !stage_a
                    && !stage_b
                    && contiguous_acc;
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
                    continue;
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
                            continue;
                        }
                        let pa = i * a_k * page_bytes_a;
                        let pb = j * page_bytes_b;
                        finish_after_loops = true;
                        let (reg_a, reg_b, reg_step) =
                            (scratch.take()?, scratch.take()?, scratch.take()?);
                        m.push(
                            Core::Unpack,
                            MirOp::Li {
                                reg: reg_a,
                                value: (pa / 16) as u32,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::Li {
                                reg: reg_b,
                                value: (pb / 16) as u32,
                            },
                        );
                        for (reg, base) in [(reg_a, extra_a), (reg_b, extra_b)] {
                            if let Some(base) = base {
                                m.push(
                                    Core::Unpack,
                                    MirOp::IArith {
                                        op: IOp::Add,
                                        d: reg,
                                        a: reg,
                                        b: base,
                                    },
                                );
                            }
                        }
                        for role in [Core::Unpack, Core::Math, Core::Pack] {
                            m.push(role, MirOp::Loop { count: a_k });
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
                        m.push(
                            Core::Unpack,
                            MirOp::Li {
                                reg: reg_step,
                                value: units_a,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::IArith {
                                op: IOp::Add,
                                d: reg_a,
                                a: reg_a,
                                b: reg_step,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::Li {
                                reg: reg_step,
                                value: units_b,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::IArith {
                                op: IOp::Add,
                                d: reg_b,
                                a: reg_b,
                                b: reg_step,
                            },
                        );
                        for role in [Core::Unpack, Core::Math, Core::Pack] {
                            m.push(role, MirOp::EndLoop);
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
                        return Err(crate::status::internal_bug(
                            "lower: the reduce arm matched another op",
                        ));
                    }
                };
                let Some(dim) = reduce_dim else {
                    return Err(crate::status::internal_bug("lower: a reduce has no fold"));
                };
                if dim == crate::ir::ReduceDim::Scalar {
                    let _ = dim;
                    eprintln!(
                        "libskamandros: {}: reduce {acc} of {x} over {dim:?} has no pool instruction",
                        ttStatus::TT_TODO_REDUCE
                    );
                    return Err(ttStatus::TT_TODO_REDUCE);
                }
                // `max` needs a `SrcB` row of exactly 1.0 (`GMPOOL` scales by
                // the exponent). It names no scaler, so the compiler's own
                // page (`plan.ones`) is the operand.
                let dt_x = k.dtype(x);
                let dtype = k.dtype(acc);
                if dtype == crate::ir::DType::Bf16 && wide {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: reduce accumulator {acc} is bf16 in a module whose Dst bank is 32-bit",
                        ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE
                    );
                    return Err(ttStatus::TT_ERROR_MATMUL_ACCUM_WIDE);
                }
                let mut scratch = Pool::new(&SCRATCH);
                let (cb_x, stage_x, page_x, extra_x) = fpu_page(
                    &mut m,
                    k,
                    &plan,
                    &param,
                    &loops,
                    x,
                    at,
                    ttStatus::TT_ERROR_REDUCE_OPERAND,
                    &mut scratch,
                )?;
                let (cb_b, stage_b, page_b, extra_b, dt_b) = match scaler {
                    Some(scaler) => {
                        let dt_s = k.dtype(scaler);
                        if dt_s != dt_x {
                            let _ = (dt_s, dt_x);
                            eprintln!(
                                "libskamandros: {}: reduce {acc} of {x}:{dt_x:?} scales by {scaler}:{dt_s:?}",
                                ttStatus::TT_ERROR_REDUCE_DTYPE
                            );
                            return Err(ttStatus::TT_ERROR_REDUCE_DTYPE);
                        }
                        let (cb, staged, page, extra) = fpu_page(
                            &mut m,
                            k,
                            &plan,
                            &param,
                            &loops,
                            scaler,
                            at,
                            ttStatus::TT_ERROR_REDUCE_OPERAND,
                            &mut scratch,
                        )?;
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
                    m.push(Core::Unpack, MirOp::CbWait { cb: cb_x, n: 1 });
                }
                if stage_b {
                    if let Some(scaler) = scaler {
                        stage(&mut m, k, alloc, &acc_mask, scaler, cb_b)?;
                    }
                    m.push(Core::Unpack, MirOp::CbWait { cb: cb_b, n: 1 });
                }
                if !k.is_acc(acc) {
                    let _ = at;
                    eprintln!(
                        "libskamandros: {}: reduce destination {acc} is {:?}, not an acc",
                        ttStatus::TT_ERROR_REDUCE_ACC,
                        k.kind_name(acc)
                    );
                    return Err(ttStatus::TT_ERROR_REDUCE_ACC);
                }
                let base = dst_reg(alloc, acc)?;
                // The accumulator's rows are written; `reg_sync` places the
                // wait for the packer to give the section back.
                // `reduce_configure_addrmod`: entry 0 clears the phase, 1 and 2
                // step `SrcB`/`Dst`, and 3 steps only the phase.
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
                    // `ADDR_MOD_1`: one `SrcB` row and one `Dst` row.
                    vec![(thread::ADDR_MOD_AB_SEC1_SrcBIncr, 1)],
                    vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, 1)],
                    // `ADDR_MOD_2`: eight of each.
                    vec![(thread::ADDR_MOD_AB_SEC2_SrcBIncr, 8)],
                    vec![(thread::ADDR_MOD_DST_SEC2_DestIncr, 8)],
                    // `ADDR_MOD_3`: no increments, the next phase.
                    vec![(thread::ADDR_MOD_AB_SEC3_SrcBIncr, 0)],
                    vec![
                        (thread::ADDR_MOD_DST_SEC3_DestIncr, 0),
                        (thread::ADDR_MOD_DST_SEC3_FidelityIncr, 1),
                    ],
                    vec![(thread::FIDELITY_BASE_Phase, 0)],
                ] {
                    m.push(Core::Math, thread_word(&entry)?);
                }
                m.push(
                    Core::Math,
                    MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: false,
                        dst_cr: false,
                    },
                );
                if dim == crate::ir::ReduceDim::Row {
                    // tt-metal's `_llk_math_reduce_` for `REDUCE_ROW`: each
                    // face pair folds into one row of the accumulator (the
                    // haloized unpack presents the face transposed, so the fold
                    // runs along the tile's original rows), and
                    // `reduce_row_perform_transpose` turns that row into the
                    // result's column 0. Only `max` reaches this arm: `sum row`
                    // is the Matrix Unit's matmul above.
                    m.push(
                        Core::Unpack,
                        MirOp::UnpackConfig {
                            unit: 0,
                            to_src: true,
                            dtype: dt_x,
                            haloize: true,
                            add_dest_cntr: false,
                            ch1_z_stride: 0,
                        },
                    );
                    m.push(
                        Core::Unpack,
                        MirOp::UnpackConfig {
                            unit: 1,
                            to_src: true,
                            dtype: dt_b,
                            haloize: false,
                            add_dest_cntr: false,
                            ch1_z_stride: 0,
                        },
                    );
                    for group in 0..2u32 {
                        let dst_off = 32 * group;
                        for half in 0..2u32 {
                            let face = 2 * group + half;
                            // One face into `SrcA` and one row of the scaler
                            // into `SrcB` (16 elements): tt-metal's AB-reduce
                            // unpack.
                            m.push(
                                Core::Unpack,
                                MirOp::Setadczw {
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
                            push_unpack_base(&mut m, cb_x, 0, page_x, extra_x)?;
                            m.push(
                                Core::Unpack,
                                MirOp::Unpacr {
                                    unit: 0,
                                    count: FACE_ELEMENTS,
                                    flip: true,
                                    addr_mode: 0,
                                },
                            );
                            m.push(
                                Core::Unpack,
                                MirOp::Setadczw {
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
                            m.push(
                                Core::Unpack,
                                MirOp::Unpacr {
                                    unit: 1,
                                    count: 16,
                                    flip: true,
                                    addr_mode: 0,
                                },
                            );
                            // The first face of a pair hands both banks back
                            // (`CLR_AB`); the second leaves them, because
                            // `TRNSPSRCB` reads the `SrcB` bank the fold just
                            // consumed (tt-metal's `CLR_AB` then `CLR_NONE`).
                            m.push(
                                Core::Math,
                                MirOp::Gmpool {
                                    flip_src_b: half == 0,
                                    flip_src_a: half == 0,
                                    addr_mod: 0,
                                    arg_max: 0,
                                    reg: base,
                                    at: dst_off,
                                    src_banks: 3,
                                },
                            );
                        }
                        // `reduce_row_perform_transpose<true>`, op for op: the
                        // high 16 bits of the fold's row go to `SrcB` rows
                        // 16..31, are transposed there and come back to the
                        // `Dst`; then the low 16 bits make the same trip. The
                        // passes are separate because `DEST_NORM` and
                        // `DEST_32B_LOW` are the two halves of one 32-bit `Dst`
                        // element, and each pass rewrites the half it moved.
                        //
                        // `Fp32_enabled` is cleared around the moves on
                        // Blackhole (tt-metal issue #449) and restored after;
                        // denormals stay enabled in `Src` so the low halves
                        // survive the moves. The sequence never touches `SrcA`,
                        // so there is no format switch here either.
                        if target == Target::Quasar {
                            // tt-metal's `_llk_math_reduce_row_max_mop_config_`
                            // (`llk_math_reduce.h:183-190`): the fold's row goes
                            // into `SrcB` rows 32..47 transposed — Quasar has no
                            // `TRNSPSRCB`, the transpose is `MOVD2B`'s own bit —
                            // and comes back into the `Dst` rows whose first
                            // column the pack keeps. tt-metal's MOP follows the
                            // transpose with an untransposed `MOVD2B` for its
                            // multi-tile accumulation; this lowering accumulates
                            // in `Dst` itself, so only the transpose is needed.
                            //
                            // `MEASURED` on qsr: the simulator drops the
                            // transpose bit (`ttsim/src/tensix.cpp`,
                            // `TENSIX_EXECUTE_MOVD2B`), so a row reduce is
                            // skipped there rather than
                            // compared (`tests/e2e.rs`, `quasar_row_reduce_skip`).
                            m.push(
                                Core::Math,
                                MirOp::Movd2b {
                                    use_dst32b_lo: false,
                                    src_row: 32,
                                    addr_mod: 0,
                                    move4_rows: false,
                                    transpose: true,
                                    reg: base,
                                    at: dst_off,
                                },
                            );
                            for chunk in 0..2u32 {
                                m.push(
                                    Core::Math,
                                    MirOp::Movb2d {
                                        use_dst32b_lo: false,
                                        src_row: 32 + 8 * chunk,
                                        addr_mod: 0,
                                        move8_rows: true,
                                        move4_rows: false,
                                        reg: base,
                                        at: dst_off + 8 * chunk,
                                    },
                                );
                            }
                        } else if wide {
                            m.push(
                                Core::Math,
                                MirOp::AluAccCtrl {
                                    fp32: true,
                                    zero_flag_src: true,
                                },
                            );
                            // The high pass, measured correct on the card: the
                            // fold's row goes to `SrcB` rows 16..31, is
                            // transposed there, and comes back as `Dst` column
                            // 0. This silicon's `MOVD2B`/`MOVB2D` with the
                            // 32-bit low operand replaces the whole element
                            // instead of merging into its low half, so the
                            // low-half pass is not emitted at all: the values
                            // arrive rounded to their high 16 bits.
                            m.push(
                                Core::Math,
                                MirOp::Movd2b {
                                    use_dst32b_lo: false,
                                    src_row: 16,
                                    addr_mod: 0,
                                    move4_rows: false,
                                    transpose: false,
                                    reg: base,
                                    at: dst_off,
                                },
                            );
                            m.push(Core::Math, MirOp::Trnspsrcb);
                            m.push(
                                Core::Math,
                                MirOp::Movd2b {
                                    use_dst32b_lo: false,
                                    src_row: 16,
                                    addr_mod: 0,
                                    move4_rows: false,
                                    transpose: false,
                                    reg: base,
                                    at: dst_off,
                                },
                            );
                            for chunk in 0..4u32 {
                                m.push(
                                    Core::Math,
                                    MirOp::Movb2d {
                                        use_dst32b_lo: false,
                                        src_row: 16 + 4 * chunk,
                                        addr_mod: 0,
                                        move4_rows: true,
                                        move8_rows: false,
                                        reg: base,
                                        at: dst_off + 4 * chunk,
                                    },
                                );
                            }
                            m.push(
                                Core::Math,
                                MirOp::AluAccCtrl {
                                    fp32: true,
                                    zero_flag_src: false,
                                },
                            );
                        } else {
                            // `reduce_row_perform_transpose<false>`, the arm
                            // tt-lang takes on Blackhole (full-fp32 row reduce
                            // is unavailable there, tt-metal #47311): a 16-bit
                            // `Dst` element is one `SrcB` element, so the fold's
                            // row is moved whole, transposed, and added back
                            // over a zeroed `SrcA` — no half split and no
                            // format switch.
                            m.push(
                                Core::Math,
                                MirOp::Movd2b {
                                    use_dst32b_lo: false,
                                    src_row: 16,
                                    addr_mod: 0,
                                    move4_rows: false,
                                    transpose: false,
                                    reg: base,
                                    at: dst_off,
                                },
                            );
                            m.push(Core::Math, MirOp::Trnspsrcb);
                            // tt-metal moves the row again after the transpose
                            // (its multi-tile accumulation). Row 16's column 0
                            // is the same element before and after the move, and
                            // the pack keeps column 0, so the fold's values
                            // survive.
                            m.push(
                                Core::Math,
                                MirOp::Movd2b {
                                    use_dst32b_lo: false,
                                    src_row: 16,
                                    addr_mod: 0,
                                    move4_rows: false,
                                    transpose: false,
                                    reg: base,
                                    at: dst_off,
                                },
                            );
                            // The two `SETRWC(CR_B, +8)`s: the transposed block
                            // is `SrcB` rows 16..31, which is where the adds
                            // read from. A counter value is four bits, so the
                            // increment instruction is what reaches 16.
                            for _ in 0..2 {
                                m.push(
                                    Core::Math,
                                    MirOp::Incrwc {
                                        src_a: 0,
                                        src_b: 8,
                                        dst: 0,
                                    },
                                );
                            }
                            m.push(
                                Core::Math,
                                MirOp::Zerosrc {
                                    zero_val: false,
                                    write_mode: true,
                                    bank_mask: false,
                                    clear_src_b: false,
                                    clear_src_a: true,
                                },
                            );
                            // Two eight-row adds over the zeroed `SrcA` copy the
                            // transposed face; `ADDR_MOD_2` steps `SrcB` and
                            // `Dst` by eight rows.
                            for _ in 0..2 {
                                m.push(
                                    Core::Math,
                                    MirOp::Elw {
                                        op: ElwOp::Add,
                                        bcast: Bcast::None,
                                        addr_mod: 2,
                                        clear: 0,
                                        accum: false,
                                        reg: base,
                                        at: dst_off,
                                        src_banks: 3,
                                    },
                                );
                            }
                        }
                        // `SETRWC(CLR_AB, 0, 0, 0, 0, SET_BD)`: hand both banks
                        // back before the next pair unpacks.
                        m.push(
                            Core::Math,
                            MirOp::Setrwc {
                                src_a: 0,
                                src_b: 0,
                                dst: 0,
                                flip_src_a: true,
                                flip_src_b: true,
                                dst_cr: false,
                            },
                        );
                    }
                    m.push(Core::Math, MirOp::WaitMatrix);
                    // The pack's edge mask keeps column 0 of every row, and the
                    // fold's column lands at rows 0..15 and 32..47; the rows
                    // between (16..31 and 48..63) would pack stale elements, so
                    // they are written as the zeros the result defines.
                    m.push(
                        Core::Math,
                        MirOp::LaneConst {
                            lreg: LReg(0),
                            bits: 0.0f32.to_bits(),
                        },
                    );
                    for row in (16..32).chain(48..DST_ROWS).step_by(2) {
                        m.push(
                            Core::Math,
                            MirOp::Sfpstore {
                                lreg: LReg(0),
                                reg: base,
                                at: row,
                                dtype: storage(crate::ir::DType::F32),
                            },
                        );
                    }
                    m.push(
                        Core::Math,
                        MirOp::Setrwc {
                            src_a: 0,
                            src_b: 0,
                            dst: 0,
                            flip_src_a: false,
                            flip_src_b: false,
                            dst_cr: false,
                        },
                    );
                    acc_mask.insert(acc, PackMask::Row);
                } else {
                    // Four faces, `SrcA` (256 elements) and the scaler's row (16
                    // elements) each: tt-metal's AB-reduce unpack, then the fold.
                    // The scaler carries the factor in row 0 of each face
                    // (`prepare_reduce_scaler`'s row-0 fill).
                    for face in 0..4u32 {
                        // One face into `SrcA` and one row of the scaler into
                        // `SrcB` (16 elements): tt-metal's AB-reduce unpack.
                        m.push(
                            Core::Unpack,
                            MirOp::Setadczw {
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
                        m.push(
                            Core::Unpack,
                            MirOp::UnpackConfig {
                                unit: 0,
                                to_src: true,
                                dtype: dt_x,
                                haloize: false,
                                add_dest_cntr: false,
                                ch1_z_stride: 0,
                            },
                        );
                        push_unpack_base(&mut m, cb_x, 0, page_x, extra_x)?;
                        m.push(
                            Core::Unpack,
                            MirOp::Unpacr {
                                unit: 0,
                                count: FACE_ELEMENTS,
                                flip: true,
                                addr_mode: 0,
                            },
                        );
                        m.push(
                            Core::Unpack,
                            MirOp::Setadczw {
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
                        m.push(
                            Core::Unpack,
                            MirOp::UnpackConfig {
                                unit: 1,
                                to_src: true,
                                dtype: dt_b,
                                haloize: false,
                                add_dest_cntr: false,
                                ch1_z_stride: 0,
                            },
                        );
                        push_unpack_base(&mut m, cb_b, 1, page_b, extra_b)?;
                        m.push(
                            Core::Unpack,
                            MirOp::Unpacr {
                                unit: 1,
                                count: 16,
                                flip: true,
                                addr_mode: 0,
                            },
                        );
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
                        let phases: &[u32] = if max {
                            &[0]
                        } else if target == Target::Quasar && dt_x != crate::ir::DType::F32 {
                            &[0]
                        } else {
                            &[3, 3, 3, 0]
                        };
                        for &addr_mod in phases {
                            m.push(
                                Core::Math,
                                if max {
                                    MirOp::Gmpool {
                                        flip_src_b: false,
                                        flip_src_a: false,
                                        addr_mod,
                                        arg_max: 0,
                                        reg: base,
                                        at: dst_off,
                                        src_banks: 3,
                                    }
                                } else {
                                    MirOp::Gapool {
                                        flip_src_b: false,
                                        flip_src_a: false,
                                        addr_mod,
                                        reg: base,
                                        at: dst_off,
                                        src_banks: 3,
                                    }
                                },
                            );
                        }
                        // `SETRWC(CLR_AB, 0, 0, 0, 0, SET_AD)`: hand both banks back
                        // and leave the counters where the face started.
                        m.push(
                            Core::Math,
                            MirOp::Setrwc {
                                src_a: 0,
                                src_b: 0,
                                dst: 0,
                                flip_src_a: true,
                                flip_src_b: true,
                                dst_cr: false,
                            },
                        );
                    }
                    m.push(Core::Math, MirOp::WaitMatrix);
                    // The pack's edge mask keeps the first row of *every* face,
                    // and the fold only writes faces 0 and 1; the packer cannot
                    // select faces, so faces 2 and 3 (the lower half of the tile)
                    // are written as the zeros the result defines.
                    m.push(
                        Core::Math,
                        MirOp::LaneConst {
                            lreg: LReg(0),
                            bits: 0.0f32.to_bits(),
                        },
                    );
                    for row in (32..DST_ROWS).step_by(2) {
                        m.push(
                            Core::Math,
                            MirOp::Sfpstore {
                                lreg: LReg(0),
                                reg: base,
                                at: row,
                                dtype: storage(crate::ir::DType::F32),
                            },
                        );
                    }
                    m.push(
                        Core::Math,
                        MirOp::Setrwc {
                            src_a: 0,
                            src_b: 0,
                            dst: 0,
                            flip_src_a: false,
                            flip_src_b: false,
                            dst_cr: false,
                        },
                    );
                    acc_mask.insert(acc, PackMask::Col);
                }
                // A staged operand's page is the compiler's: release it once
                // the fold has drained it.
                for (cb, staged) in [(cb_x, stage_x), (cb_b, stage_b)] {
                    if staged {
                        m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
                    }
                }
            }
            // The arms above cover every `Op`; the matmul/sum-row one is
            // guarded, so the compiler cannot see it does, and a new variant
            // lands here loudly rather than in a silent default.
            _ => {
                return Err(crate::status::internal_bug(
                    "lower: an op reached the catch-all arm",
                ));
            }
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
        eprintln!(
            "libskamandros: {}: an expand arrival on {cb:?} was waited for but its done count never ran: no Pop of the cb at the expand's own rate released it, and the next trip's done wait would hang",
            ttStatus::TT_INTERNAL_BUG
        );
        return Err(ttStatus::TT_INTERNAL_BUG);
    }
    Ok(m)
}

/// The `ADDR_MOD` of each of the tile's sixteen `MVMUL`s, in tt-metal's order
/// (`matmul_configure_mop` for a full 32x32 tile, `llk_math_matmul.h:415-458`).
const MATMUL_ORDER: [u32; 16] = [0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0, 2, 0, 1, 0, 5];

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
fn matmul_config(m: &mut MachineKernel, b_transpose: bool, lofi: bool) -> Result<(), ttStatus> {
    // tt-metal's transposed `SrcA` reads the face pair the other way round.
    let (am1_srca, am4_srca) = if b_transpose { (32u16, 16u16) } else { (16, 32) };
    // `matmul_configure_addrmod` (`llk_math_matmul.h:52-372`), mod for mod and
    // in tt-metal's own order: `ADDR_MOD_0`, `5`, `1`, `2`, `4`, the A/B word
    // and the DST word of each. The destination fields are the recorded
    // payload's only positioning: its `MVMUL`s carry `dst_row = 0` and the
    // unit's counter walks the tile, eight rows an instruction, reloading
    // from the checkpoint at `ADDR_MOD_4` and clearing at `ADDR_MOD_5`
    // (`llk_math_matmul.h:83-135`). The per-instruction path (no `SKAM_MOP`)
    // positions each `MVMUL` by its own `dst_row` instead, which is this
    // repository's sequence and is left as it is.
    // The destination fields belong to the counter-driven form only; the
    // per-instruction path carries each row in the `MVMUL` itself.
    // The recorded words carry their `Dst` row (`at = 8*(i&7)`), exactly as
    // the per-instruction path emits them, so the destination fields stay at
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
        (
            vec![
                (thread::ADDR_MOD_AB_SEC1_SrcAIncr, am1_srca),
                (thread::ADDR_MOD_AB_SEC1_SrcBCR, 1),
            ],
            vec![(thread::ADDR_MOD_DST_SEC1_DestIncr, 8)],
        ),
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
            vec![
                (thread::ADDR_MOD_DST_SEC4_DestIncr, 0),
                (thread::ADDR_MOD_DST_SEC4_DestCR, 1),
            ],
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
const UNPACK_GPR_TMP0: u8 = crate::riscv::reg::A2;
const UNPACK_GPR_TILE_SIZE_A: u8 = 36;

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
fn matmul_configure_unpack_mop(
    m: &mut MachineKernel,
    tile_units: u32,
) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::backend::{block, cond};
    use tt_isa::cfg::blackhole::thcon;
    // `load_replay_buf(0, 12, ...)` under `lltt::record<NoExec>` (`exec = 0,
    // load = 1`; `runtime/sfpi/include/lltt.h:20-40`), `replay_buf_run_len` =
    // 12 / 2 = 6 (`llk_unpack_AB_matmul.h:57-58`).
    m.push(
        Core::Unpack,
        MirOp::Replay {
            index: 0,
            count: 12,
            exec: false,
            load: true,
        },
    );
    for cfg in [
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG3_Base_cntx1_address.addr32(),
    ] {
        m.push(
            Core::Unpack,
            MirOp::UnpacrWord {
                unit: 0,
                flip: true,
                addr_mode: 0,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::RdCfg {
                gpr: UNPACK_GPR_TMP0,
                cfg,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::AddDmaReg {
                d: UNPACK_GPR_TMP0,
                a: UNPACK_GPR_TMP0,
                b: UNPACK_GPR_TILE_SIZE_A,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::Stallwait {
                block: block::CONFIG,
                cond: cond::SCALAR_OUTSTANDING,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::Wrcfg {
                input: UNPACK_GPR_TMP0,
                cfg,
            },
        );
        // A `WRCFG` takes two cycles; tt-metal closes each half with `TTI_NOP`
        // (`llk_unpack_AB_matmul.h:114,135`).
        m.push(Core::Unpack, MirOp::Nop);
    }

    // The counters and banks are the first tile's (`matmul_tile_mop` writes
    // them once per block); this function only loads the replay's tile-size
    // GPR, one tile here (`kt_dim` = 1).
    m.push(
        Core::Unpack,
        MirOp::Li {
            reg: reg::T0,
            value: tile_units,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::SetDmaReg {
            value: reg::T0,
            target: UNPACK_GPR_TILE_SIZE_A,
            high: false,
        },
    );

    // `ckernel_unpack_template(false, false, replay_insn(0, 6), 0, 0, 0,
    // replay_insn(6, 6), 0, 0)` (`llk_unpack_AB_matmul.h:196-206`), programmed
    // by `program()`; word 0 is the one slot it leaves alone because the `MOP`
    // carries the count (`ckernel_template.h:389-403`).
    let run = 6;
    let words = crate::encode::unpack_template_words(
        crate::encode::replay_word(0, run, false, false)?,
        crate::encode::replay_word(run, run, false, false)?,
    );
    // `program()` opens with `mop_sync()` before it writes the nine words
    // (`ckernel_template.h:393`): this template is reprogrammed inside the
    // program (once per matmul op), and the write must not overtake an
    // expansion still in flight.
    m.push(Core::Unpack, MirOp::MopSync);
    m.push(
        Core::Unpack,
        MirOp::Li {
            reg: reg::T4,
            value: MOP_CFG_BASE,
        },
    );
    for (i, word) in words.iter().enumerate().skip(1) {
        m.push(
            Core::Unpack,
            MirOp::Li {
                reg: reg::T5,
                value: *word,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::Sw {
                value: reg::T5,
                base: reg::T4,
                at: 4 * i as i32,
            },
        );
    }
    m.push(Core::Unpack, MirOp::Fence);
    Ok(())
}

fn matmul_configure_mop(
    m: &mut MachineKernel,
    b_transpose: bool,
    lofi: bool,
    phases: u32,
) -> Result<(), ttStatus> {
    // `load_replay_buf(ckernel::math::replay_buf_offset, replay_buf_len, ...)`
    // (`llk_math_matmul.h:395-408`): `replay_buf_len` is 16 for the full tile,
    // and the recorded `MVMUL`s carry `dst_row = 0` (the counter positions
    // them). `lltt::record<NoExec>` is `exec = 0, load = 1`
    // (`runtime/sfpi/include/lltt.h:26-33`).
    m.push(
        Core::Math,
        MirOp::Replay {
            index: MATH_REPLAY_OFFSET,
            count: MATMUL_ORDER.len() as u16,
            exec: false,
            load: true,
        },
    );
    for (i, addr_mod) in MATMUL_ORDER.iter().enumerate() {
        let last = i + 1 == MATMUL_ORDER.len();
        // The sixteenth product is `ADDR_MOD_5` with `CLR_NONE` under high
        // fidelity; a packed product clears the reused bank on it instead
        // (`llk_math_matmul.h:475-491`).
        m.push(
            Core::Math,
            MirOp::Mvmul {
                reg: Dst(0),
                at: 0,
                addr_mod: *addr_mod,
                flip_a: lofi && last,
                flip_b: false,
                b_transpose,
                src_banks: 3,
            },
        );
    }

    // `ckernel_template tmp(1 /* outer */, inner_loops, lltt::replay_insn(offset, len))`
    // (`llk_math_matmul.h:530`, `:510`): the inner count is the fidelity's
    // phase count under high fidelity, one otherwise, and the loop slot is the
    // replay word — start and length only, both low bits clear
    // (`lltt::replay_insn`, `runtime/sfpi/include/lltt.h:36-40`).
    let replay = crate::encode::replay_word(
        u32::from(MATH_REPLAY_OFFSET),
        MATMUL_ORDER.len() as u32,
        false,
        false,
    )?;
    // High fidelity's end op hands `SrcA` back once the phases are done
    // (`tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, ..., SET_ABD_F))`,
    // `llk_math_matmul.h:518-527`; `ct_dim >= rt_dim` selects `SrcA`).
    let end0 = if lofi {
        crate::encode::NOP_WORD
    } else {
        crate::encode::setrwc_word(0, 0, 0, true, false)?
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
    let words = crate::encode::mop_template_words(inner, end0, replay);
    m.push(Core::Math, MirOp::MopSync);
    m.push(
        Core::Math,
        MirOp::Li {
            reg: reg::T4,
            value: MOP_CFG_BASE,
        },
    );
    for (i, word) in words.iter().enumerate() {
        m.push(
            Core::Math,
            MirOp::Li {
                reg: reg::T5,
                value: *word,
            },
        );
        m.push(
            Core::Math,
            MirOp::Sw {
                value: reg::T5,
                base: reg::T4,
                at: 4 * i as i32,
            },
        );
    }
    // The stores must be visible to the expander before the `MOP` that reads
    // them reaches it (`tt-firmware`'s `load_mop_config`: the nine stores and
    // then its `publish()`, a bare `fence`).
    m.push(Core::Math, MirOp::Fence);

    // `math::reset_counters(p_setrwc::SET_ABD_F)` (`llk_math_matmul.h:866`):
    // the counters and the fidelity phase start at zero, once per program.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    Ok(())
}

/// The compute core's replay buffer is shared by the FPU and SFPU halves;
/// tt-metal's math code records into the upper half
/// (`ckernel::math::replay_buf_offset`, `cmath_common.h:29`).
const MATH_REPLAY_OFFSET: u16 = 16;

/// `DEST_TARGET_REG_CFG_MATH_Offset`'s config word
/// (`cfg_defines.h:31`, the address tt-metal's `set_dst_write_addr` writes).
const DEST_TARGET_REG_CFG_MATH_OFFSET: u16 = 1;

/// The math MOP is probed behind `SKAM_MOP`: the expander has no host-side
/// oracle (ttsim refuses a recorded range) and has wedged the card, so the
/// default path stays the per-instruction sequence until it is proven.
fn matmul_mop() -> bool {
    std::env::var_os("SKAM_MOP").is_some()
}

/// tt-metal's fidelity phase count for a product of these two dtypes
/// (`matmul_device_operation.cpp:3412-3421`): `LoFi` is one phase for a packed
/// product, `HiFi4` four when the inputs are 32-bit (Blackhole; Wormhole uses
/// `HiFi3` because of tt-metal issue #38306), and `HiFi2` two otherwise.
fn matmul_fidelity_phases(dt_a: DType, dt_b: DType) -> u32 {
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
const MOP_CFG_BASE: u32 = 0xFFB8_0000;

/// tt-metal's `transpose_dest_32b<false>`: transpose `reg`'s four 16x16 faces
/// within themselves, in place. The face arrangement is the unpacker's job
/// (`transpose_of_faces`), which is why `transpose_tile` calls this arm for a
/// 32-bit `Dst`.
///
/// The sequence is `llk_math_transpose_dest.h:35-142`: the low 16-bit half of
/// every face is moved to `SrcA` (`ckernel_template::run`, the first eight
/// instructions of the replay buffer), the high half is moved through `SrcB`
/// and written back with `MOVB2D` (`:51-83`), and the low halves are merged
/// into the `Dst` element last (`:72-82`). The low half is moved under
/// `Float16_b` and the high half under `Tf32` (`:48`, `:54`); the `Dst` low-half
/// operand is `DEST_32B_LOW` only for the low pass, and `MOVD2B`'s
/// `use_dst32b_lo` is clear for the high pass. The earlier transcription set
/// `use_dst32b_lo` on the high pass too, which is the `UseDst32b && UseDst32bLo`
/// write combination TEN-4245 forbids on `MOVA2D`/`MOVB2D` — not this sequence,
/// which tt-metal runs and tests on Blackhole
/// (`tt_llk/tests/python_tests/test_transpose_dest.py:36,55-56`).
fn transpose_dst(m: &mut MachineKernel, reg: Dst) -> Result<(), ttStatus> {
    // `ADDR_MOD_1`: nothing moves. Both `Config` words go out whole, because
    // `Config` outlives the program that wrote it.
    m.push(
        Core::Math,
        MirOp::ThreadWord {
            addr: thread::ADDR_MOD_AB_SEC0_SrcAIncr.addr32() + 1,
            value: 0,
        },
    );
    m.push(
        Core::Math,
        MirOp::ThreadWord {
            addr: thread::ADDR_MOD_DST_SEC0_DestIncr.addr32() + 1,
            value: 0,
        },
    );
    // `DISABLE_IMPLIED_SRCA_FMT`: the manual `SrcA` format switches below only
    // take effect with the inferred format off.
    m.push(
        Core::Math,
        MirOp::ThreadWord {
            addr: thread::DISABLE_IMPLIED_SRCA_FMT_Base.addr32(),
            value: 1,
        },
    );
    // PRESERVE source denormals: the halves are raw 16-bit images, not numbers.
    m.push(
        Core::Math,
        MirOp::AluAccCtrl {
            fp32: true,
            zero_flag_src: true,
        },
    );
    // The counters this thread inherits are whatever the previous op left;
    // every row below is absolute.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    // `STALLWAIT(STALL_MATH, WAIT_SFPU | MATH | SRCA_VLD | SRCB_VLD)`
    // (`llk_math_transpose_dest.h:179`), immediately after `reset_counters`.
    // `MOVB2A` does not wait for `SrcA[MatrixUnit.SrcABank]` and `MOVD2B` does
    // not wait for `SrcB[MatrixUnit.SrcBBank]`, so the dummy publications from
    // `unpack_set_srcb_dummy_valid` must be fenced here.
    m.push(Core::Math, MirOp::WaitSrcValid);
    let hold = 1u32;
    // The low 16 bits of every face go to `SrcA`, transposed. tt-metal's
    // `ckernel_template::run` walks the four faces; the `srca` operand steps
    // by sixteen per face.
    m.push(Core::Math, MirOp::SrcAFormat { format: 5 });
    for face in 0..4u32 {
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(
                Core::Math,
                MirOp::Movd2b {
                    use_dst32b_lo: true,
                    src_row: src,
                    addr_mod: hold,
                    move4_rows: true,
                    transpose: false,
                    reg,
                    at: face * 16 + 4 * i as u32,
                },
            );
        }
        m.push(Core::Math, MirOp::Trnspsrcb);
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(
                Core::Math,
                MirOp::Movb2a {
                    src_a_row: face * 16 + 4 * i as u32,
                    addr_mod: hold,
                    move4_rows: true,
                    src_b_row: src,
                },
            );
        }
    }
    // tt-metal's `!transpose_of_faces` arm (`llk_math_transpose_dest.h:51-83`):
    // the unpacker has already swapped the faces, so each face is only
    // transposed within itself. The high halves are read under the `SrcA` Tf32
    // format set at `:54` and `MOVD2B`'s `DEST_NORM` (i.e. `use_dst32b_lo`
    // clear), transposed, and written back with `MOVB2D(DEST_NORM)`.
    m.push(Core::Math, MirOp::SrcAFormat { format: 4 });
    for face in 0..4u32 {
        for (i, src) in [16u32, 20, 24, 28].into_iter().enumerate() {
            m.push(
                Core::Math,
                MirOp::Movd2b {
                    use_dst32b_lo: false,
                    src_row: src,
                    addr_mod: hold,
                    move4_rows: true,
                    transpose: false,
                    reg,
                    at: face * 16 + 4 * i as u32,
                },
            );
        }
        m.push(Core::Math, MirOp::Trnspsrcb);
        for (i, src) in [16u32, 20, 24].into_iter().enumerate() {
            m.push(
                Core::Math,
                MirOp::Movb2d {
                    use_dst32b_lo: false,
                    src_row: src,
                    addr_mod: hold,
                    move4_rows: true,
                    move8_rows: false,
                    reg,
                    at: face * 16 + 4 * i as u32,
                },
            );
        }
        m.push(
            Core::Math,
            MirOp::Movb2d {
                use_dst32b_lo: false,
                src_row: 28,
                addr_mod: hold,
                move4_rows: true,
                move8_rows: false,
                reg,
                at: face * 16 + 12,
            },
        );
    }
    // All the high halves are back; write the low halves from `SrcA`.
    m.push(
        Core::Math,
        MirOp::AluAccCtrl {
            fp32: false,
            zero_flag_src: true,
        },
    );
    m.push(Core::Math, MirOp::SrcAFormat { format: 0 });
    for band in 0..8u32 {
        m.push(
            Core::Math,
            MirOp::Mova2d {
                use_dst32b_lo: true,
                src_row: 8 * band,
                addr_mod: hold,
                move8_rows: true,
                reg,
                at: 8 * band,
            },
        );
    }
    // Restore the state the rest of the program expects.
    m.push(
        Core::Math,
        MirOp::ThreadWord {
            addr: thread::DISABLE_IMPLIED_SRCA_FMT_Base.addr32(),
            value: 0,
        },
    );
    m.push(
        Core::Math,
        MirOp::AluAccCtrl {
            fp32: true,
            zero_flag_src: false,
        },
    );
    // `SETRWC(CLR_AB, SET_ABD)`: hand both source banks back.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: true,
            flip_src_b: true,
            dst_cr: false,
        },
    );
    Ok(())
}

/// One whole `SETC16` `ThreadConfig` word composed from `fields`.
fn thread_word(fields: &[(tt_isa::cfg::ThreadConfigField, u16)]) -> Result<MirOp, ttStatus> {
    let Some(first) = fields.first() else {
        return Err(crate::status::internal_bug(
            "lower: a thread config has no fields",
        ));
    };
    let mut entry = tt_isa::arch::blackhole::backend::ThreadConfigEntry::zeroed(first.0.addr32());
    for &(field, value) in fields {
        entry = match entry.set(field, value) {
            Ok(entry) => entry,
            Err(_) => {
                return Err(crate::status::internal_bug(format_args!(
                    "lower: thread config value {value} does not fit {field:?}"
                )));
            }
        };
    }
    Ok(MirOp::ThreadWord {
        addr: entry.addr32(),
        value: entry.value(),
    })
}

/// The CB an `Src`-read operand takes, and whether it had to be staged: a
/// `load` already has a page, while a computed value is packed into the
/// compiler's page for it (see [`stage`]). `err` is the operand rule the
/// calling op reports when the value has neither.
#[allow(clippy::too_many_arguments)]
fn fpu_page(
    m: &mut MachineKernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: crate::ir::OpId,
    at: OpId,
    err: ttStatus,
    scratch: &mut Pool,
) -> Result<(Cb, bool, u32, Option<u8>), ttStatus> {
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
            Op::Load {
                buffer,
                offset,
                shape,
                ..
            } => (buffer, offset, shape),
            _ => {
                return Err(crate::status::internal_bug(
                    "lower: a page offset was asked of a value that is not a load",
                ));
            }
        };
        let (offset, extra) = page_offset(
            m,
            k,
            plan,
            param,
            loops,
            Core::Unpack,
            buffer,
            page,
            access,
            scratch,
        )?;
        return Ok((cb, false, offset, extra));
    }
    // A scalar launch argument is the mover's page: the unpacker has already
    // staged it in `Dst`, and an FPU broadcast reads the page's first element.
    // It is not packed from a `Dst` value, so it is not `staged`.
    if let Some(cb) = plan.scalar_page.get(&id).copied() {
        return Ok((cb, false, 0, None));
    }
    // Not a `load`: the value lives in `Dst` and the `Src` path reads L1, so
    // the compiler packs it into a page it owns. The verifier admits only
    // f32/bf16 operands, which is also what a staging `Pack` takes.
    let _ = at;
    let cb = cb_id(plan.staged.get(&id).copied().ok_or_else(|| {
        let _ = (id, value);
        err
    })?);
    Ok((cb, true, 0, None))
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
#[allow(clippy::too_many_arguments)]
fn emit_cb_base(
    m: &mut MachineKernel,
    core: Core,
    cb: Cb,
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
            Some(unit) => m.push(core, MirOp::WaitUnpacker { unit }),
            None => m.push(core, MirOp::WaitPacker),
        }
    }
    // A run-time page index names a register the caller may also have named as
    // the address accumulator, so copy it to `T1` first. The address build
    // below uses only `T0` (accumulator) and `T2` (immediates).
    if let Some(extra) = extra {
        if extra != reg::T1 {
            m.push(
                core,
                MirOp::IArith {
                    op: IOp::Or,
                    d: reg::T1,
                    a: extra,
                    b: reg::ZERO,
                },
            );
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
    m.push(
        core,
        MirOp::Lw {
            reg: reg::T0,
            base: reg::A6,
            at: cb_at + crate::riscv::cb::LIMIT,
        },
    );
    m.push(
        core,
        MirOp::Lw {
            reg: reg::T2,
            base: reg::A6,
            at: cb_at + crate::riscv::cb::SIZE,
        },
    );
    m.push(
        core,
        MirOp::IArith {
            op: IOp::Sub,
            d: reg::T0,
            a: reg::T0,
            b: reg::T2,
        },
    );
    m.push(
        core,
        MirOp::Li {
            reg: reg::T2,
            value: 4,
        },
    );
    m.push(
        core,
        MirOp::IArith {
            op: IOp::Srl,
            d: reg::T0,
            a: reg::T0,
            b: reg::T2,
        },
    );
    // The unpacker's base word is in 16-byte units of the tile *before* the
    // page (`-1`), and the compile-time part of the page offset is the same
    // unit, so the two are one constant.
    if units == 1 {
        // `-1 + 1` is nothing.
    } else if units == 0 {
        m.push(
            core,
            MirOp::Li {
                reg: reg::T2,
                value: 1,
            },
        );
        m.push(
            core,
            MirOp::IArith {
                op: IOp::Sub,
                d: reg::T0,
                a: reg::T0,
                b: reg::T2,
            },
        );
    } else {
        m.push(
            core,
            MirOp::Li {
                reg: reg::T2,
                value: units - 1,
            },
        );
        m.push(
            core,
            MirOp::IArith {
                op: IOp::Add,
                d: reg::T0,
                a: reg::T0,
                b: reg::T2,
            },
        );
    }
    if extra.is_some() {
        m.push(
            core,
            MirOp::IArith {
                op: IOp::Add,
                d: reg::T0,
                a: reg::T0,
                b: reg::T1,
            },
        );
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
        m.push(
            core,
            MirOp::Li {
                reg: reg::T2,
                value: (<tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE
                    + 4 * u64::from(cfg)) as u32,
            },
        );
        m.push(
            core,
            MirOp::Sw {
                value: reg::T0,
                base: reg::T2,
                at: 0,
            },
        );
        return Ok(());
    }
    m.push(
        core,
        MirOp::SetDmaReg {
            value: reg::T0,
            target: crate::encode::BASE_GPR as u8,
            high: false,
        },
    );
    m.push(
        core,
        MirOp::SetDmaReg {
            value: reg::T0,
            target: crate::encode::BASE_GPR as u8,
            high: true,
        },
    );
    m.push(
        core,
        MirOp::Stallwait {
            block: block::CONFIG,
            cond: cond::SCALAR_OUTSTANDING,
        },
    );
    m.push(
        core,
        MirOp::Wrcfg {
            input: crate::encode::BASE_GPR as u8,
            cfg,
        },
    );
    m.push(core, MirOp::Nop);
    if unpack_unit.is_some() {
        m.push(
            core,
            MirOp::Stallwait {
                block: block::UNPACKER | block::CONFIG,
                cond: cond::CONFIG_BUSY,
            },
        );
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
/// the `Dst` row changes.
fn unpack_config_cached(m: &mut MachineKernel, cache: &mut [Option<MirOp>; 2], cfg: MirOp) {
    let MirOp::UnpackConfig { unit, .. } = cfg else {
        return;
    };
    if cache[usize::from(unit)] != Some(cfg) {
        m.push(Core::Unpack, cfg);
        cache[usize::from(unit)] = Some(cfg);
    }
}

/// Point the unpacker at a cb page: the Blackhole instruction sequence, or
/// Quasar's buffer-descriptor form.
pub(crate) fn push_unpack_base(
    m: &mut MachineKernel,
    cb: Cb,
    unit: u8,
    offset: u32,
    extra: Option<u8>,
) -> Result<(), ttStatus> {
    use tt_isa::cfg::blackhole::thcon;
    if m.target == Target::Quasar {
        m.push(
            Core::Unpack,
            MirOp::QuasarUnpackBase {
                cb,
                unit,
                offset,
                extra,
            },
        );
        return Ok(());
    }
    let cfg = match unit {
        0 => thcon::THCON_SEC0_REG3_Base_address.addr32(),
        1 => thcon::THCON_SEC1_REG3_Base_address.addr32(),
        _ => return Err(ttStatus::TT_ERROR_UNPACR),
    };
    emit_cb_base(m, Core::Unpack, cb, cfg, offset, extra, Some(unit), true)
}

/// As [`push_unpack_base`], with the drain already emitted by the caller (a
/// tile writes both operands' bases after one drain, as tt-metal's
/// `_llk_unpack_configure_addresses_` does).
fn push_unpack_base_quiet(
    m: &mut MachineKernel,
    cb: Cb,
    unit: u8,
    offset: u32,
    extra: Option<u8>,
) -> Result<(), ttStatus> {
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
fn unpack_bases_together(
    m: &mut MachineKernel,
    cache: &mut [Option<(Cb, u32, Option<u8>)>; 2],
    a: (Cb, u32, Option<u8>),
    b: (Cb, u32, Option<u8>),
) -> Result<(), ttStatus> {
    if cache[1] == Some(a) && cache[0] == Some(b) {
        return Ok(());
    }
    if m.target != Target::Blackhole {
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
        return Ok(());
    }
    // No per-tile drain: the pair goes into the context the previous tile is
    // not unpacking from, which is tt-metal's `wait_for_next_context(2)` with
    // two contexts in flight (`llk_unpack_AB_matmul.h:389-427`).
    push_unpack_base_quiet(m, a.0, 1, a.1, a.2)?;
    push_unpack_base_quiet(m, b.0, 0, b.1, b.2)?;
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
    m.push(
        Core::Unpack,
        MirOp::Li {
            reg: reg::T1,
            value: 0xffe8_0000 + 4 * (8 + u32::from(SEM_UNPACK_SYNC)),
        },
    );
    m.push(
        Core::Unpack,
        MirOp::Sw {
            value: reg::ZERO,
            base: reg::T1,
            at: 0,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::Stallwait {
            block: block::UNPACKER,
            cond: 1 << 10,
        },
    );
    cache[1] = Some(a);
    cache[0] = Some(b);
    Ok(())
}

/// Point the packer at a cb page: the Blackhole instruction sequence, or
/// Quasar's buffer-descriptor form.
pub(crate) fn push_pack_base(
    m: &mut MachineKernel,
    cb: Cb,
    offset: u32,
    extra: Option<u8>,
) -> Result<(), ttStatus> {
    use tt_isa::cfg::blackhole::thcon;
    if m.target == Target::Quasar {
        m.push(Core::Pack, MirOp::QuasarPackBase { cb, offset, extra });
        return Ok(());
    }
    emit_cb_base(
        m,
        Core::Pack,
        cb,
        thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(),
        offset,
        extra,
        None,
        true,
    )
}

/// The Tensix GPR the packer's per-tile page stride is staged in (one page in
/// 16-byte units). GPR *n* is halves `2n`/`2n + 1`; 24 is the base's, so 25 is
/// free.
const PACK_STRIDE_GPR: u8 = 25;

/// Advance the packer's base one page (`T0`, 16-byte units, already staged by
/// the previous [`push_pack_base`]) and rewrite the L1 destination.
///
/// `set_dst_write_addr`/`set_packer_strides` leave the destination in the DMA
/// register between tiles, and tt-metal's compiled pack stream walks it per
/// tile with `TTI_ADDDMAREG` instead of rebuilding the base
/// (`cpack_common.h`'s staged form). The packer must be idle before its
/// destination register is rewritten: `WaitPacker` is the same stall the
/// staged write takes.
fn push_pack_base_next(m: &mut MachineKernel) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::backend::{block, cond};
    use tt_isa::cfg::blackhole::thcon;
    // tt-metal's per-tile walk is `ADDDMAREG`, then the config-bus stall, then
    // `WRCFG` (`llk_pack_common.h`/`cpack_common.h`): the packer consumes its
    // destination word in order, so the config-bus stall is what orders the
    // rewrite against the previous tile's pack, and the per-tile packer-idle
    // wait the staged path takes is not repeated here.
    m.push(
        Core::Pack,
        MirOp::AddDmaReg {
            d: crate::encode::BASE_GPR as u8,
            a: crate::encode::BASE_GPR as u8,
            b: PACK_STRIDE_GPR,
        },
    );
    m.push(
        Core::Pack,
        MirOp::Stallwait {
            block: block::CONFIG,
            cond: cond::SCALAR_OUTSTANDING,
        },
    );
    m.push(
        Core::Pack,
        MirOp::Wrcfg {
            input: crate::encode::BASE_GPR as u8,
            cfg: thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(),
        },
    );
    m.push(Core::Pack, MirOp::Nop);
    Ok(())
}

fn page_offset(
    m: &mut MachineKernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    core: Core,
    buffer: OpId,
    offset: OpId,
    access: [crate::ir::Dim; 2],
    scratch: &mut Pool,
) -> Result<(u32, Option<u8>), ttStatus> {
    let (dtype, page) = match *k.at(buffer) {
        Op::Cb { dtype, page, .. } => (dtype, page),
        _ => {
            eprintln!(
                "libskamandros: {}: page offset of buffer {buffer}: {:?} is not a cb",
                ttStatus::TT_ERROR_NOT_A_BUFFER,
                k.at(buffer)
            );
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let (page_unit, page_elems, page_bytes) = crate::ir::unit_of(page, dtype)?;
    // A **row** unit's index is a row of the buffer, and a tile page holds
    // thirty-two of them: the page is `index / 32` and the byte inside it is
    // the tiled order's placement (`narrow_pair`'s `row_within`, the same
    // arithmetic on the copy side). Reading the index as a whole page scaled
    // every row past 7 out of the block (`load 1,32 %cb[32]` named page 32).
    let unit = crate::ir::access_shape(access)?;
    let narrow = matches!(
        unit,
        crate::ir::RegShape::Row | crate::ir::RegShape::RowRun { .. }
    );
    let rows_per_page: u32 = if page_unit == crate::ir::RegShape::Tile {
        32
    } else {
        1
    };
    let el = u32::from(dtype.bytes());
    let face = 256u32
        .checked_mul(el)
        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let row_bytes = 16u32
        .checked_mul(el)
        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let row_byte = |n: u32| -> Result<u32, ttStatus> {
        if rows_per_page == 1 {
            return n
                .checked_mul(page_bytes)
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW);
        }
        let row = n % rows_per_page;
        let within = (row / 16)
            .checked_mul(2 * face)
            .and_then(|b| b.checked_add((row % 16).checked_mul(row_bytes)?))
            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
        (n / rows_per_page)
            .checked_mul(page_bytes)
            .and_then(|b| b.checked_add(within))
            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)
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
    let scalar = unit == crate::ir::RegShape::Scalar;
    let column = unit == crate::ir::RegShape::Column;
    let unit_byte = |n: u32| -> Result<u32, ttStatus> {
        let bytes = if scalar && page_unit == crate::ir::RegShape::Tile {
            // Element `n` is row `n/32`, column `n%32`, of the tiled page.
            row_byte(n / 32)?.checked_add(
                (n % 32)
                    .checked_mul(el)
                    .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?,
            )
        } else if scalar {
            // A row or column page is a linear run of elements.
            n.checked_mul(el)
        } else if column && page_unit == crate::ir::RegShape::Tile {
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
            let n = u32::try_from(n)
                .ok()
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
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
            scalar_with(
                k,
                &mut ops,
                param,
                loops,
                offset,
                index,
                scratch,
                &COMPUTE_INDEX,
                plan,
                &m.cbs,
            )?;
            // The encoder adds a run-time page index *after* turning the base
            // into the interface's 16-byte units, so the register holds the
            // index scaled by the page's units.
            let scale = scratch.take()?;
            if narrow && rows_per_page > 1 {
                // The row's byte inside its page, then its page's bytes:
                // `row_within` over the low five bits, as on the copy side.
                let row = scratch.take()?;
                ops.push(MirOp::Li {
                    reg: scale,
                    value: rows_per_page,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Rem,
                    d: row,
                    a: index,
                    b: scale,
                });
                let page_index = scratch.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Div,
                    d: page_index,
                    a: index,
                    b: scale,
                });
                ops.push(MirOp::Li {
                    reg: scale,
                    value: page_bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: page_index,
                    a: page_index,
                    b: scale,
                });
                // `row_within`: ((row % 32) / 16) * (2 * face) + (row % 16) * row_bytes.
                let sixteen = scratch.take()?;
                ops.push(MirOp::Li {
                    reg: sixteen,
                    value: 16,
                });
                let pair = scratch.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Div,
                    d: pair,
                    a: row,
                    b: sixteen,
                });
                ops.push(MirOp::Li {
                    reg: sixteen,
                    value: 2 * face,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: pair,
                    a: pair,
                    b: sixteen,
                });
                ops.push(MirOp::Li {
                    reg: sixteen,
                    value: 16,
                });
                let low = scratch.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Rem,
                    d: low,
                    a: row,
                    b: sixteen,
                });
                ops.push(MirOp::Li {
                    reg: sixteen,
                    value: row_bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: low,
                    a: low,
                    b: sixteen,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: low,
                    a: low,
                    b: pair,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: index,
                    a: low,
                    b: page_index,
                });
                scratch.give(low);
                scratch.give(pair);
                scratch.give(sixteen);
                scratch.give(row);
                scratch.give(page_index);
                ops.push(MirOp::Li {
                    reg: scale,
                    value: 16,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Div,
                    d: index,
                    a: index,
                    b: scale,
                });
            } else if scalar && page_unit != crate::ir::RegShape::Tile {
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
                ops.push(MirOp::Li {
                    reg: scale,
                    value: el,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: index,
                    a: index,
                    b: scale,
                });
                ops.push(MirOp::Li {
                    reg: scale,
                    value: 16,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Div,
                    d: index,
                    a: index,
                    b: scale,
                });
            } else if scalar || column && page_unit == crate::ir::RegShape::Tile {
                // An element or column inside a tile page sits at the tiled
                // order's byte; nothing names one at a run-time index yet.
                eprintln!(
                    "libskamandros: {}: a run-time {} index into a tile page has no byte placement yet",
                    ttStatus::TT_TODO_ACCESS_SHAPE,
                    if scalar { "scalar" } else { "column" },
                );
                return Err(ttStatus::TT_TODO_ACCESS_SHAPE);
            } else {
                ops.push(MirOp::Li {
                    reg: scale,
                    value: page_bytes / 16,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: index,
                    a: index,
                    b: scale,
                });
            }
            for op in ops {
                m.push(core, op);
            }
            scratch.give(scale);
            Ok((0, Some(index)))
        }
    }
}

/// `SrcA op SrcB -> Dst` with `SrcB` broadcast: tt-metal's
/// `eltwise_binary_configure_addrmod` and its `ELWADD`/`ELWSUB`/`ELWMUL` MOP.
/// The tile is `SrcA` and the narrow value `SrcB`; `ADDR_MOD_0` steps `SrcA` and
/// `Dst` eight rows per instruction and, except for a row or scalar broadcast,
/// steps `SrcB` too, and the end op hands both banks back.
///
/// Both operands are unpacked from L1 pages: a `load`'s page, or the compiler's
/// staged page for a computed value (or for an `acc`, which an FPU op never
/// reads from `Dst`).
#[allow(clippy::too_many_arguments)]
fn fpu_broadcast(
    m: &mut MachineKernel,
    k: &Kernel,
    plan: &Plan,
    alloc: &Alloc,
    acc_mask: &BTreeMap<OpId, PackMask>,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    value: crate::ir::OpId,
    op: BOp,
    tile: crate::ir::OpId,
    narrow: crate::ir::OpId,
    bcast: Bcast,
    at: OpId,
    target: Target,
) -> Result<(), ttStatus> {
    let mut scratch = Pool::new(&SCRATCH);
    let (cb_a, stage_a, page_a, extra_a) = fpu_page(
        m,
        k,
        plan,
        param,
        loops,
        tile,
        at,
        ttStatus::TT_TODO_BROADCAST,
        &mut scratch,
    )?;
    let (cb_b, stage_b, page_b, extra_b) = fpu_page(
        m,
        k,
        plan,
        param,
        loops,
        narrow,
        at,
        ttStatus::TT_TODO_BROADCAST,
        &mut scratch,
    )?;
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
            m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        }
    }
    // One face is two instructions of eight rows. `ELWMUL` is the Matrix
    // Unit's *sliced* multiply: one pass takes the top four mantissa bits of
    // each operand and each further phase adds the next slice into the same
    // `Dst` rows, so a single pass is a five-bit product. tt-metal's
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
    let wide = |dt: crate::ir::DType| matches!(dt, crate::ir::DType::F32);
    let phases: u32 = if !matches!(op, BOp::Mul) {
        1
    } else if target != Target::Quasar || (wide(dt_a) && wide(dt_b)) {
        4
    } else if wide(dt_a) || wide(dt_b) {
        2
    } else {
        1
    };
    // The counters start at 0 and `ADDR_MOD_0` steps `SrcA` and `Dst` eight
    // rows per instruction, and `SrcB` too unless the broadcast holds it still.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    // The two chips' unpackers hand the broadcast over differently: Quasar has
    // no `Src` destination-face counter and hands each bank back on the ELW
    // itself, while Blackhole's `SETADCZW` names both faces and its `SETRWC`
    // clears the banks between them. The Quasar arm is tt-metal's
    // `llk_unpack_binary_broadcast_operands.h` / `llk_math_eltwise_binary_broadcast.h`
    // pair, op for op.
    if target == Target::Quasar {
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
        // `Dst` never moves here: the eight-row band is the instruction's own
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
                            return Err(crate::status::internal_bug(
                                "lower: the FPU broadcast has no broadcast mode",
                            ));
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
                (
                    thread::ADDR_MOD_DST_SEC0_FidelityClear,
                    u16::from(phases > 1),
                ),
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
                    (thread::ADDR_MOD_DST_SEC3_FidelityIncr, 1),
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
            m.push(
                Core::Math,
                MirOp::LaneConst {
                    lreg: LReg(0),
                    bits: 0.0f32.to_bits(),
                },
            );
            for row in (0..DST_ROWS).step_by(2) {
                m.push(
                    Core::Math,
                    MirOp::Sfpstore {
                        lreg: LReg(0),
                        reg: out,
                        at: row,
                        dtype: if m.dst_is_16_bit {
                            crate::ir::DType::Bf16
                        } else {
                            crate::ir::DType::F32
                        },
                    },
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
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: true,
                    u1: false,
                    z0: Some(face),
                    z1: Some(0),
                },
            );
            m.push(
                Core::Unpack,
                MirOp::UnpackConfig {
                    unit: 0,
                    to_src: true,
                    dtype: dt_a,
                    haloize: false,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
            push_unpack_base(m, cb_a, 0, page_a, extra_a)?;
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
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
        // `Dst` rows, so a single pass is a five-bit product. tt-metal's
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
            // `UNPACR1_FACE(0 /*Dst Face Idx*/, srcb_face_index(face), ...)`).
            if face < srcb_posts {
                m.push(
                    Core::Unpack,
                    MirOp::Setadczw {
                        w0: None,
                        w1: None,
                        u0: false,
                        u1: true,
                        // Unit 1's face is `z1`: the encoder records
                        // `state.face[1]` from it, and the `Unpacr` below emits
                        // that as the unpacker's z. Writing it into `z0` (unit 0's
                        // slot, disabled here) left `SrcB` reading face 0 for
                        // every face, and the math waited for the face it never
                        // came (`Setadczw`'s `u0`/`u1` are write enables).
                        z0: None,
                        z1: Some(b_face(face)),
                    },
                );
                m.push(
                    Core::Unpack,
                    MirOp::UnpackConfig {
                        unit: 1,
                        to_src: true,
                        dtype: dt_b,
                        haloize: false,
                        add_dest_cntr: false,
                        ch1_z_stride: 0,
                    },
                );
                push_unpack_base(m, cb_b, 1, page_b, extra_b)?;
                m.push(
                    Core::Unpack,
                    MirOp::Unpacr {
                        unit: 1,
                        // The page's faces hold the row's two halves, one per
                        // face (`srcb_face_index`, the LLK's row-broadcast case),
                        // so a face's unpack is a whole face's elements.
                        count: FACE_ELEMENTS,
                        flip: true,
                        addr_mode: 0,
                    },
                );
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
                        MirOp::Elw {
                            op: match op {
                                BOp::Add => ElwOp::Add,
                                BOp::Sub => ElwOp::Sub,
                                BOp::Mul => ElwOp::Mul,
                                other => {
                                    return Err(crate::status::internal_bug(format_args!(
                                        "lower: an SFPU broadcast of {other:?}"
                                    )));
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
    } else {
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
                            return Err(crate::status::internal_bug(
                                "lower: the FPU broadcast has no broadcast mode",
                            ));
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
        // from its base — the `Dst` counter reloads from the address register, and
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
        // face. The banks go back for the next face's unpack, `Dst` takes the next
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
            m.push(
                Core::Math,
                MirOp::LaneConst {
                    lreg: LReg(0),
                    bits: 0.0f32.to_bits(),
                },
            );
            for row in (0..DST_ROWS).step_by(2) {
                m.push(
                    Core::Math,
                    MirOp::Sfpstore {
                        lreg: LReg(0),
                        reg: out,
                        at: row,
                        dtype: if m.dst_is_16_bit {
                            crate::ir::DType::Bf16
                        } else {
                            crate::ir::DType::F32
                        },
                    },
                );
            }
        }
        for face in 0..4u32 {
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: true,
                    u1: false,
                    z0: Some(face),
                    z1: None,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::UnpackConfig {
                    unit: 0,
                    to_src: true,
                    dtype: dt_a,
                    haloize: false,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
            push_unpack_base(m, cb_a, 0, page_a, extra_a)?;
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
                    unit: 0,
                    count: FACE_ELEMENTS,
                    flip: true,
                    addr_mode: 0,
                },
            );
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
                    return Err(crate::status::internal_bug(
                        "lower: the FPU broadcast has no broadcast mode",
                    ));
                }
            };
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: false,
                    u1: true,
                    z0: Some(b_face),
                    z1: None,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::UnpackConfig {
                    unit: 1,
                    to_src: true,
                    dtype: dt_b,
                    haloize: false,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
            push_unpack_base(m, cb_b, 1, page_b, extra_b)?;
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
                    unit: 1,
                    count: FACE_ELEMENTS,
                    flip: true,
                    addr_mode: 0,
                },
            );
            // tt-metal's blackhole MOP is a phase loop whose body is the face's
            // eight-row pair (`eltwise_binary_configure_mop_standard`,
            // `llk_math_eltwise_binary.h:168-192`): the pair's first instruction
            // steps `SrcA`/`Dst` eight rows with `ADDR_MOD_0`, and its second is the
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
                        MirOp::Elw {
                            op: match op {
                                BOp::Add => ElwOp::Add,
                                BOp::Sub => ElwOp::Sub,
                                BOp::Mul => ElwOp::Mul,
                                other => {
                                    return Err(crate::status::internal_bug(format_args!(
                                        "lower: an SFPU broadcast of {other:?}"
                                    )));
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
            // at 0 and the `SFPU` afterwards addresses `Dst` relative to 0.
            m.push(
                Core::Math,
                MirOp::Setrwc {
                    src_a: 0,
                    src_b: 0,
                    dst: 0,
                    flip_src_a: true,
                    flip_src_b: true,
                    dst_cr: false,
                },
            );
        }
    }
    // The counters are back to 0 for the `SFPU`, which addresses `Dst` relative
    // to them.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
        }
    }
    Ok(())
}

/// Pack a computed value's `Dst` rows into the compiler's page for it, so the
/// FPU can read it from `Src`. This is the store path's circular-buffer operation without a
/// caller buffer: the math core publishes the section, the packer drains it
/// into the page and publishes the page, and the unpacker waits for that page.
fn stage(
    m: &mut MachineKernel,
    k: &Kernel,
    alloc: &Alloc,
    acc_mask: &BTreeMap<OpId, PackMask>,
    value: crate::ir::OpId,
    cb: Cb,
) -> Result<(), ttStatus> {
    let id = owner(k, value);
    let dtype = k.dtype(id);
    m.push(Core::Pack, MirOp::CbReserve { cb, n: 1 });
    m.push(
        Core::Pack,
        MirOp::SetPackConfig {
            dtype,
            mask: acc_mask[&id],
            l1_acc: false,
        },
    );
    m.push(
        Core::Pack,
        MirOp::SetPackOffset {
            reg: dst_reg(alloc, id)?,
            at: 0,
        },
    );
    push_pack_base(m, cb, 0, None)?;
    m.push(
        Core::Pack,
        MirOp::PackRows {
            rows: DST_ROWS,
            last: true,
        },
    );
    m.push(Core::Pack, MirOp::CbPush { cb, n: 1 });
    Ok(())
}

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
/// `Dst`, so every row of the lane path reads the same value -- the broadcast.
///
/// The page is published once and never popped: the argument cannot change
/// during a launch, and a use inside a loop would otherwise need one page per
/// trip.
fn lower_scalar_page(
    m: &mut MachineKernel,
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
        return Err(crate::status::internal_bug(
            "lower: a scalar page outside the reader segment",
        ));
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
    let index = *param
        .get(&value)
        .ok_or(ttStatus::TT_TODO_SCALAR_PARAMETER)?;
    let arg = *plan
        .arg_block
        .get(index as usize)
        .ok_or(ttStatus::TT_TODO_SCALAR_PARAMETER)?;
    m.push(Core::Reader, MirOp::CbReserve { cb, n: 1 });
    let mut pool = Pool::new(&MOVER_POOL);
    let word = pool.take()?;
    let ptr = pool.take()?;
    let step = pool.take()?;
    m.push(Core::Reader, MirOp::LoadArg { reg: word, arg });
    m.push(
        Core::Reader,
        MirOp::Li {
            reg: ptr,
            value: info.base,
        },
    );
    m.push(
        Core::Reader,
        MirOp::Li {
            reg: step,
            value: 4,
        },
    );
    m.push(
        Core::Reader,
        MirOp::Loop {
            count: info.page_bytes / 4,
        },
    );
    m.push(
        Core::Reader,
        MirOp::Sw {
            value: word,
            base: ptr,
            at: 0,
        },
    );
    m.push(
        Core::Reader,
        MirOp::IArith {
            op: IOp::Add,
            d: ptr,
            a: ptr,
            b: step,
        },
    );
    m.push(Core::Reader, MirOp::EndLoop);
    m.push(Core::Reader, MirOp::CbPush { cb, n: 1 });
    // One wait, at the start of the compute program: the page never changes,
    // so every later use reads it without another circular-buffer operation.
    let reg = dst_reg(alloc, value)?;
    m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
    unpack_tile(m, cb, info.dtype, TILE_ELEMENTS, 0, None, reg)?;
    Ok(())
}

/// Publish a computed scalar for the lane path: evaluate its cone into a
/// register, replicate the word across the page's first four rows, and stage
/// those rows into the value's `Dst` home -- all on the unpack role, at the publish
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
/// the first row. One `SFPLOAD` fills its 32 lanes from four `Dst` rows, so
/// the replication covers rows 0-3 (64 words), not just the read row: the
/// lanes reading rows 2-3 would otherwise pick up whatever the page held
/// past the published words. The replication is stores with word offsets,
/// not a loop, so `reg_sync`'s cross-role loop pairing is untouched.
#[allow(clippy::too_many_arguments)]
fn stage_computed_scalar(
    m: &mut MachineKernel,
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::ir::OpId],
    alloc: &Alloc,
    value: crate::ir::OpId,
    cb: Cb,
) -> Result<(), ttStatus> {
    m.push(Core::Unpack, MirOp::CbReserve { cb, n: 1 });
    // The value register is taken first out of `STAGE_POOL`, so it is `A2`:
    // the CB encodings scratch `T0`/`T1`/`T2`/`T6`, and the value must survive
    // every op below. The temporaries live only inside the evaluation.
    let mut pool = Pool::mover(&STAGE_POOL);
    let dest = pool.take()?;
    let mut ops = Vec::new();
    scalar_with(
        k,
        &mut ops,
        param,
        loops,
        value,
        dest,
        &mut pool,
        &COMPUTE_INDEX,
        plan,
        &m.cbs,
    )?;
    for op in ops {
        m.push(Core::Unpack, op);
    }
    let info = m.cbs[cb];
    let ptr = pool.take()?;
    m.push(
        Core::Unpack,
        MirOp::Li {
            reg: ptr,
            value: info.base,
        },
    );
    for row in 0..64u32 {
        m.push(
            Core::Unpack,
            MirOp::Sw {
                value: dest,
                base: ptr,
                at: row as i32 * 4,
            },
        );
    }
    m.push(Core::Unpack, MirOp::CbPush { cb, n: 1 });
    m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
    let home = dst_reg(alloc, owner(k, value))?;
    unpack_tile(m, cb, info.dtype, TILE_ELEMENTS, 0, None, home)?;
    m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
    Ok(())
}

/// The literal trip count of a bound, if it has one.
fn bound_const(k: &Kernel, bound: OpId) -> Option<u32> {
    match k.const_i32(bound) {
        Some(n) if n >= 0 => Some(n as u32),
        _ => None,
    }
}

/// Emit `dim` into `dest` as role RISC-V integer ops: a literal, or an index
/// expression over literals, scalar parameters, grid coordinates, enclosing
/// loop indices and ordinary arithmetic.
#[allow(clippy::too_many_arguments)]
fn scalar_with(
    k: &Kernel,
    role: &mut Vec<MirOp>,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::ir::OpId],
    dim: OpId,
    dest: u8,
    scratch: &mut Pool,
    counters: &[u8],
    plan: &Plan,
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
) -> Result<(), ttStatus> {
    eval(
        k, role, param, loops, dim, dest, scratch, counters, plan, cbs,
    )
}

/// Emit the value `value` into `dest`; `scratch` supplies the temporaries a
/// right-hand operand needs.
#[allow(clippy::too_many_arguments)]
fn eval(
    k: &Kernel,
    role: &mut Vec<MirOp>,
    param: &BTreeMap<OpId, u32>,
    loops: &[crate::ir::OpId],
    value: crate::ir::OpId,
    dest: u8,
    scratch: &mut Pool,
    counters: &[u8],
    plan: &Plan,
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
) -> Result<(), ttStatus> {
    // An enclosing loop's induction value is in that loop's counter register.
    if let Some(depth) = loops.iter().rposition(|v| *v == value) {
        let a = *counters.get(depth).ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
        role.push(MirOp::IArith {
            op: IOp::Add,
            d: dest,
            a,
            b: reg::ZERO,
        });
        return Ok(());
    }
    let op = k.op(value).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
    match *op {
        Op::Const {
            dtype: crate::ir::DType::I32,
            bits,
            ..
        } => {
            role.push(MirOp::Li {
                reg: dest,
                value: bits,
            });
            Ok(())
        }
        Op::Variable { .. } => {
            let index = *param.get(&value).ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
            let arg = *plan
                .arg_block
                .get(index as usize)
                .ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
            role.push(MirOp::LoadArg { reg: dest, arg });
            Ok(())
        }
        Op::GridCoord { axis, .. } => {
            role.push(MirOp::LoadCoord { reg: dest, axis });
            Ok(())
        }
        // A comparison is index arithmetic too: it produces a `bool` scalar,
        // which is `1`/`0` in a GPR (a datapath lane is `-1`/`0`), so the
        // cast to an index is a rename and the branch is a plain `beq`.
        Op::Binary { op, a, b, .. } if op.returns_bool() => {
            eval(k, role, param, loops, a, dest, scratch, counters, plan, cbs)?;
            let right = scratch.take()?;
            eval(
                k, role, param, loops, b, right, scratch, counters, plan, cbs,
            )?;
            match op {
                BOp::Cmplt => role.push(MirOp::IArith {
                    op: IOp::Slt,
                    d: dest,
                    a: dest,
                    b: right,
                }),
                BOp::Cmpgt => role.push(MirOp::IArith {
                    op: IOp::Slt,
                    d: dest,
                    a: right,
                    b: dest,
                }),
                // `a >= b` is `!(a < b)`.
                BOp::Cmpge => {
                    role.push(MirOp::IArith {
                        op: IOp::Slt,
                        d: dest,
                        a: dest,
                        b: right,
                    });
                    role.push(MirOp::IArith {
                        op: IOp::Eq,
                        d: dest,
                        a: dest,
                        b: reg::ZERO,
                    });
                }
                BOp::Eq => role.push(MirOp::IArith {
                    op: IOp::Eq,
                    d: dest,
                    a: dest,
                    b: right,
                }),
                BOp::NotEq => role.push(MirOp::IArith {
                    op: IOp::Ne,
                    d: dest,
                    a: dest,
                    b: right,
                }),
                other => {
                    let _ = other;
                    eprintln!(
                        "libskamandros: {}: index expression {value}: comparison {other:?} has no RISC-V form",
                        ttStatus::TT_TODO_LOOP_ADDRESS
                    );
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
            eval(
                k, role, param, loops, b, right, scratch, counters, plan, cbs,
            )?;
            role.push(MirOp::IArith {
                op,
                d: dest,
                a: dest,
                b: right,
            });
            scratch.give(right);
            Ok(())
        }
        Op::Cast { src, dtype } => {
            eval(
                k, role, param, loops, src, dest, scratch, counters, plan, cbs,
            )?;
            match (k.dtype(src), dtype) {
                // A bool scalar is already `1`/`0`.
                (DType::Bool, DType::Bool) | (DType::Bool, DType::I32) => {}
                // `(bool)x` is `x != 0`, exactly the datapath's cast.
                (DType::I32, DType::Bool) => role.push(MirOp::IArith {
                    op: IOp::Ne,
                    d: dest,
                    a: dest,
                    b: reg::ZERO,
                }),
                (DType::I32, DType::I32) => {}
                (from, to) => {
                    let _ = (from, to);
                    eprintln!(
                        "libskamandros: {}: index cast {src} from {from:?} to {to:?} has no RISC-V form",
                        ttStatus::TT_TODO_LOOP_ADDRESS
                    );
                    return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
                }
            }
            Ok(())
        }
        Op::Select {
            cond,
            if_true,
            if_false,
        } => {
            let c = scratch.take()?;
            eval(k, role, param, loops, cond, c, scratch, counters, plan, cbs)?;
            let f = scratch.take()?;
            eval(
                k, role, param, loops, if_false, f, scratch, counters, plan, cbs,
            )?;
            eval(
                k, role, param, loops, if_true, dest, scratch, counters, plan, cbs,
            )?;
            role.push(MirOp::Cmov {
                cond: c,
                a: dest,
                b: f,
                d: dest,
            });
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
                Op::Cb { dtype, len, .. } => (dtype, len),
                _ => {
                    let _ = buffer;
                    eprintln!(
                        "libskamandros: {}: index load of buffer {buffer}: {:?} is not a cb",
                        ttStatus::TT_ERROR_NOT_A_BUFFER,
                        k.at(buffer)
                    );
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
            let cb = *plan
                .cb
                .get(&buffer)
                .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
            let cb = cbs.get(cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
            let el = dtype.bytes();
            match k.const_i32(offset) {
                Some(n) if n >= 0 => {
                    let bytes = u32::try_from(n)
                        .ok()
                        .and_then(|n| n.checked_mul(el))
                        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                    role.push(MirOp::Li {
                        reg: dest,
                        value: cb
                            .base
                            .checked_add(bytes)
                            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?,
                    });
                }
                _ => {
                    let off = scratch.take()?;
                    role.push(MirOp::Li {
                        reg: dest,
                        value: cb.base,
                    });
                    eval(
                        k, role, param, loops, offset, off, scratch, counters, plan, cbs,
                    )?;
                    if el != 1 {
                        let scale = scratch.take()?;
                        role.push(MirOp::Li {
                            reg: scale,
                            value: el,
                        });
                        role.push(MirOp::IArith {
                            op: IOp::Mul,
                            d: off,
                            a: off,
                            b: scale,
                        });
                        scratch.give(scale);
                    }
                    role.push(MirOp::IArith {
                        op: IOp::Add,
                        d: dest,
                        a: dest,
                        b: off,
                    });
                    scratch.give(off);
                }
            }
            role.push(MirOp::Lw {
                reg: dest,
                base: dest,
                at: 0,
            });
            Ok(())
        }
        _ => {
            eprintln!(
                "libskamandros: {}: index expression {value} is {:?}, which has no RISC-V value",
                ttStatus::TT_TODO_LOOP_ADDRESS,
                op
            );
            Err(ttStatus::TT_TODO_LOOP_ADDRESS)
        }
    }
}

/// The cb's page count as a number the error messages can print.
fn at_len(len: Dim) -> Dim {
    len
}

/// `SFPGT`'s `SET_VD`: write `-1`/`0` into the `VD` lane instead of the flags.
const SFPSET_VD: u32 = 8;
/// `SFPGT`'s `SET_CC`: set the lane flags.
const SFPSET_CC: u32 = 1;
/// `SFPENCC` takes the mask from `VW`: `first` 3 enables it (bit 0), 2 resets
/// every lane's flag (bit 1), and `mod1` 10 is the form the SFPU bodies use.
const SFPENCC_ON: MirOp = MirOp::SfpEncc {
    first: 3,
    second: 0,
    mod1: 10,
};
const SFPENCC_OFF: MirOp = MirOp::SfpEncc {
    first: 2,
    second: 0,
    mod1: 10,
};

/// `d = a < b` as `-1`/`0` lanes. `SFPGT` compares its `VD` lane against `VC`
/// and writes the result into `VD`, so the right-hand value moves into the
/// destination first.
///
/// On Quasar the value-writing form has no encoding the simulator implements
/// (`tensix_sfpgt: instr_mod1=8`), so the encoder expands it into the flag
/// sequence (`encode::quasar_math_op`); the lowering stays the same for both
/// chips.
fn sfp_lt(role: &mut Vec<MirOp>, a: LReg, b: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a: b, d });
    role.push(MirOp::SfpGt {
        mod1: SFPSET_VD,
        fp32: true,
        vc: a,
        vd: d,
    });
}

/// `d = a > b`, in the same shape.
fn sfp_gt(role: &mut Vec<MirOp>, a: LReg, b: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a, d });
    role.push(MirOp::SfpGt {
        mod1: SFPSET_VD,
        fp32: true,
        vc: b,
        vd: d,
    });
}

/// `d = a >= b`: the inverse of `<`, which `SFPLE` has as one instruction.
fn sfp_ge(role: &mut Vec<MirOp>, a: LReg, b: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a: b, d });
    role.push(MirOp::SfpLe {
        mod1: SFPSET_VD,
        fp32: true,
        vc: a,
        vd: d,
    });
}

/// `d = cond != 0 ? t: f`, lanewise. `d = f` first, then the lane flags from
/// the condition (a lane bool is `-1`/`0`, and `SFPGT` against the zero lane
/// turns `-1` into a set flag), then `d = t` only where the flag is set.
fn sfp_select(role: &mut Vec<MirOp>, cond: LReg, t: LReg, f: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a: f, d });
    role.push(SFPENCC_ON);
    role.push(MirOp::SfpGt {
        mod1: SFPSET_CC,
        // A bool lane is `-1`/`0`, and this test is on its bits.
        fp32: false,
        vc: cond,
        vd: LReg(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16),
    });
    role.push(MirOp::SfpMov { a: t, d });
    role.push(SFPENCC_OFF);
}

/// `d = a > b ? a: b`. With the flags set to `a > b`, the destination takes
/// `b` everywhere and `a` where the flag holds.
fn sfp_max(role: &mut Vec<MirOp>, a: LReg, b: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a: b, d });
    role.push(SFPENCC_ON);
    role.push(MirOp::SfpGt {
        mod1: SFPSET_CC,
        fp32: true,
        vc: b,
        vd: a,
    });
    role.push(MirOp::SfpMov { a, d });
    role.push(SFPENCC_OFF);
}

/// `d = a < b ? a: b`, the mirror: the destination takes `b` everywhere and
/// `a` where `b > a`, i.e. where `a` is the smaller.
fn sfp_min(role: &mut Vec<MirOp>, a: LReg, b: LReg, d: LReg) {
    role.push(MirOp::SfpMov { a: b, d });
    role.push(SFPENCC_ON);
    role.push(MirOp::SfpGt {
        mod1: SFPSET_CC,
        fp32: true,
        vc: a,
        vd: b,
    });
    role.push(MirOp::SfpMov { a, d });
    role.push(SFPENCC_OFF);
}

/// The RISC-V form of an index arithmetic op; a comparison or `pow` is not
/// one.
fn int_op(op: BOp) -> Option<IOp> {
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
/// them in a lane instead of reading a `Dst` tile, which is what lets the
/// unfold write its coefficients and masks as ordinary `const` values.
/// The lane image of a constant's bits: a `bf16` constant is its sixteen-bit
/// element (zyx's `Constant::BF16([u8; 2])`), and a lane holds the f32 it widens
/// to, the high half of that word.
fn lane_image(dtype: crate::ir::DType, bits: u32) -> u32 {
    match dtype {
        crate::ir::DType::Bf16 => (bits & 0xffff) << 16,
        _ => bits,
    }
}

/// `bits` is `from`'s lane image; the same value as `to`'s, when a lane
/// immediate can carry the conversion.
fn convert_image(from: crate::ir::DType, to: crate::ir::DType, bits: u32) -> Option<u32> {
    match (from, to) {
        (a, b) if a == b => Some(bits),
        // A bf16 element is already the f32 image (it widened to reach the lane).
        (crate::ir::DType::Bf16, crate::ir::DType::F32) => Some(bits),
        // zyx's `bf16::from_f32`: `(x.to_bits >> 16) as u16`, widened back.
        (crate::ir::DType::F32, crate::ir::DType::Bf16) => Some((bits >> 16) << 16),
        _ => None,
    }
}

fn scalar_const(k: &Kernel, v: crate::ir::OpId) -> Option<u32> {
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

/// `2^x` for one tile of `Dst` rows, in lane registers.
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
fn exp2_body(
    role: &mut Vec<MirOp>,
    src: Dst,
    out: Dst,
    rows: &[u32],
    la: LReg,
    dtype: crate::ir::DType,
) {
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
    role.push(MirOp::LaneConst {
        lreg: LReg(2),
        bits: C231,
    });
    role.push(MirOp::LaneConst {
        lreg: LReg(6),
        bits: NEG_C231,
    });
    for &row in rows {
        role.push(MirOp::Sfpload {
            lreg: la,
            reg: src,
            at: row,
            dtype,
        });
        // tmp = x + c231, nf = tmp - c231, f = x - nf.
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: la,
            b: LReg(2),
            d: LReg(3),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: LReg(3),
            b: LReg(2),
            d: LReg(4),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: la,
            b: LReg(4),
            d: LReg(5),
        });
        // n = bits(tmp) - bits(c231), as a two's complement integer.
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::IAdd,
            a: LReg(3),
            b: LReg(6),
            d: la,
        });
        // The underflow predicate, carried in lane 6 (free once `n` is formed)
        // until the result is ready: `nf + 126 < 0`, i.e. the result's true
        // exponent is below the smallest normal. The exponent lane itself is an
        // integer, so the test is made on the integer part as a float.
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 0,
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: 126.0f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(4),
            b: LReg(7),
            d: LReg(7),
        });
        role.push(MirOp::SfpEncc {
            first: 3,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::SfpSetcc {
            mod1: SETCC_LT0,
            a: LReg(7),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: NEG_ONE,
        });
        role.push(MirOp::SfpEncc {
            first: 2,
            second: 0,
            mod1: MASK_ON,
        });
        // The overflow predicate shares that lane: `nf - 128 >= 0` marks the
        // lanes whose true exponent is at or above 255, where the result is
        // `+inf`. The two masks are disjoint, so the lane carries `-1` for
        // underflow, `+1` for overflow and `0` otherwise. tt-metal's
        // `_sfpu_exp2_fp32_accurate_` leaves those lanes at its `r * inf`
        // seed; without the guard `Setexp` wraps the 8-bit exponent field, so
        // `2^246` comes back `2^-10` and `silu(-170)` returns `-170`, not `-0`.
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: (-128.0f32).to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(4),
            b: LReg(7),
            d: LReg(7),
        });
        role.push(MirOp::SfpEncc {
            first: 3,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::SfpSetcc {
            mod1: SETCC_GTE0,
            a: LReg(7),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 1.0f32.to_bits(),
        });
        role.push(MirOp::SfpEncc {
            first: 2,
            second: 0,
            mod1: MASK_ON,
        });
        // s = f ln 2, then the Horner chain into lane 4.
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: std::f32::consts::LN_2.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(5),
            b: LReg(7),
            d: LReg(3),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(4),
            bits: (1.0f32 / 5040.0).to_bits(),
        });
        for c in [
            1.0f32 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ] {
            role.push(MirOp::LaneConst {
                lreg: LReg(7),
                bits: c.to_bits(),
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: LReg(4),
                b: LReg(3),
                d: LReg(5),
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: LReg(5),
                b: LReg(7),
                d: LReg(4),
            });
        }
        // The result's exponent is the polynomial's plus n.
        role.push(MirOp::SfpExexp {
            mod1: 1,
            a: LReg(4),
            d: LReg(3),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::IAdd,
            a: LReg(3),
            b: la,
            d: LReg(5),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Setexp,
            a: LReg(4),
            b: LReg(5),
            d: LReg(5),
        });
        // Underflow: `2^k` with `k` below the smallest normal is zero. tt-metal's
        // exp tests its clamped exponent the same way ("if k == 0, exp(x) = 0
        // (fixes -inf case)"); without it `Setexp` wraps the exponent, and a
        // masked score of `-1000` comes back around `1e34` instead of zero.
        role.push(MirOp::SfpEncc {
            first: 3,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::SfpSetcc {
            mod1: SETCC_NE0,
            a: LReg(6),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(5),
            bits: 0,
        });
        role.push(MirOp::SfpEncc {
            first: 2,
            second: 0,
            mod1: MASK_ON,
        });
        // Clear the `-1` so the remaining nonzero marker is the overflow's
        // `+1`, then give those lanes `+inf`, the value tt-metal's `r * inf`
        // seed leaves where its `nearby(e < 255)` guard skips the `Setexp`.
        role.push(MirOp::SfpEncc {
            first: 3,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::SfpSetcc {
            mod1: SETCC_LT0,
            a: LReg(6),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 0,
        });
        role.push(MirOp::SfpEncc {
            first: 3,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::SfpSetcc {
            mod1: SETCC_NE0,
            a: LReg(6),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(5),
            bits: 0x7f80_0000,
        });
        role.push(MirOp::SfpEncc {
            first: 2,
            second: 0,
            mod1: MASK_ON,
        });
        role.push(MirOp::Sfpstore {
            lreg: LReg(5),
            reg: out,
            at: row,
            dtype,
        });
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
fn rsqrt_body(
    role: &mut Vec<MirOp>,
    src: Dst,
    out: Dst,
    rows: &[u32],
    la: LReg,
    dtype: crate::ir::DType,
) -> Result<(), ttStatus> {
    // `_init_sqrt_`'s accurate-mode constants.
    const MAGIC: u32 = 0x5f11_10a0;
    const P1: f32 = 2.2825186;
    const P2: f32 = 2.2533049;
    const INF_BITS: u32 = 0x7f80_0000;
    const NAN_BITS: u32 = 0x7fc0_0000;
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(MirOp::Sfpload {
            lreg: la,
            reg: src,
            at: row,
            dtype,
        });
        // `x` lives in lane 2 for the rest of the row: the cast is a plain move
        // here, and lane 2 is the body's first scratch lane.
        role.push(MirOp::SfpMov { a: la, d: LReg(2) });
        // `i = bits(x) >> 1`, logically: the amount lane holds the integer 1 and
        // `SFPSHFT` negates it in its own lane.
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: 1,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Shr,
            a: LReg(2),
            b: LReg(7),
            d: LReg(3),
        });
        // `y = reinterpret(MAGIC - i)`.
        role.push(MirOp::LaneConst {
            lreg: LReg(0),
            bits: MAGIC,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a: LReg(0),
            b: LReg(3),
            d: LReg(3),
        });
        // `xy = x y`, `c = (-y) xy`.
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(2),
            b: LReg(3),
            d: LReg(4),
        });
        role.push(MirOp::UnarySfp {
            op: UnarySfpOp::Neg,
            a: LReg(3),
            d: LReg(5),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(5),
            b: LReg(4),
            d: LReg(4),
        });
        // `y = y (P1 + c (P2 + c))`.
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: P2.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(6),
            b: LReg(4),
            d: LReg(6),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(6),
            b: LReg(4),
            d: LReg(6),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: P1.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(6),
            b: LReg(7),
            d: LReg(6),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(3),
            b: LReg(6),
            d: LReg(3),
        });
        // `xy = x y`, `one_minus_xyy = 1 + (-y) xy`.
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(2),
            b: LReg(3),
            d: LReg(4),
        });
        role.push(MirOp::UnarySfp {
            op: UnarySfpOp::Neg,
            a: LReg(3),
            d: LReg(5),
        });
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 1.0f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(5),
            b: LReg(4),
            d: LReg(5),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(5),
            b: LReg(6),
            d: LReg(5),
        });
        // `y = one_minus_xyy (y/2) + y`.
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 0.5f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(3),
            b: LReg(6),
            d: LReg(6),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: LReg(5),
            b: LReg(6),
            d: LReg(5),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: LReg(5),
            b: LReg(3),
            d: LReg(3),
        });
        // The guard: `bits(x) != 0 && bits(x) != +inf`. The integer difference
        // `inf_bits - bits(x)` is the other branch's value, reinterpreted. The
        // two "not zero" tests go through `i32 -> f32` and two ordered compares
        // each, because a nonzero integer is a nonzero float at every magnitude
        // (the conversion saturates at `±2^31`, which is still nonzero) and the
        // SFPU's own integer predicate, `SFPSETCC`'s `NE0`, has no IR op
        // expressing it.
        role.push(MirOp::LaneConst {
            lreg: LReg(4),
            bits: INF_BITS,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a: LReg(4),
            b: LReg(2),
            d: LReg(5),
        });
        for op in cast_lanes(DType::I32, DType::F32, LReg(5), LReg(6), LReg(0))? {
            role.push(op);
        }
        role.push(MirOp::LaneConst {
            lreg: LReg(7),
            bits: 0.0f32.to_bits(),
        });
        sfp_gt(role, LReg(6), LReg(7), LReg(6));
        sfp_lt(role, LReg(6), LReg(7), LReg(7));
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a: LReg(6),
            b: LReg(7),
            d: LReg(6),
        });
        for op in cast_lanes(DType::I32, DType::F32, LReg(2), LReg(7), LReg(0))? {
            role.push(op);
        }
        role.push(MirOp::LaneConst {
            lreg: LReg(4),
            bits: 0.0f32.to_bits(),
        });
        sfp_gt(role, LReg(7), LReg(4), LReg(7));
        sfp_lt(role, LReg(7), LReg(4), LReg(4));
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a: LReg(7),
            b: LReg(4),
            d: LReg(7),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: LReg(6),
            b: LReg(7),
            d: LReg(6),
        });
        sfp_select(role, LReg(6), LReg(3), LReg(5), LReg(1));
        // A negative input (but not `-0`) is NaN: tt-metal's `!FAST_APPROX`
        // tail.
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: 0.0f32.to_bits(),
        });
        sfp_lt(role, LReg(2), LReg(6), LReg(7));
        role.push(MirOp::LaneConst {
            lreg: LReg(6),
            bits: NAN_BITS,
        });
        sfp_select(role, LReg(7), LReg(6), LReg(1), LReg(3));
        role.push(MirOp::Sfpstore {
            lreg: LReg(3),
            reg: out,
            at: row,
            dtype,
        });
    }
    Ok(())
}

/// `1/y` in the lane: `src/unfold.rs`'s `reciprocal` step for step. Its
/// `bitcast` to `i32` is the lane word itself here, so the body is one
/// sequence for every dtype — a bf16 element is widened by `SFPLOAD` and the
/// result narrowed by `SFPSTORE`'s format.
///
/// `la` is the input and lane 1 the result; the other six lanes are scratch.
fn reciprocal_body(
    role: &mut Vec<MirOp>,
    src: Dst,
    out: Dst,
    rows: &[u32],
    la: LReg,
    steps: usize,
    dtype: crate::ir::DType,
) {
    const MANT: u32 = 0x007f_ffff;
    const NEG_ONE: u32 = 0xbf80_0000;
    const EMASK: u32 = 0xff80_0000;
    const K0: f32 = 0.323_232_501_745_224;
    const K1: f32 = 1.454_545_974_731_445_3;
    const K2: f32 = 2.121_212_482_452_392_6;
    const ABS: u32 = 0x7fff_ffff;
    const SIGN: u32 = 0x8000_0000;
    let (neg, tmp, est, scale, t) = (LReg(2), LReg(3), LReg(4), LReg(5), LReg(6));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(MirOp::Sfpload {
            lreg: la,
            reg: src,
            at: row,
            dtype,
        });
        // `setman(-1.0, y)`: the sign and exponent of `-1.0` with the input's
        // mantissa, which is negative and scaled to `[1, 2)`.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: MANT,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: la,
            b: tmp,
            d: neg,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: NEG_ONE,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a: neg,
            b: tmp,
            d: neg,
        });
        // `scale = ~bits(y)` with the mantissa cleared, halved.
        role.push(MirOp::UnarySfp {
            op: UnarySfpOp::BitNot,
            a: la,
            d: scale,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: EMASK,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: scale,
            b: tmp,
            d: scale,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: 0.5f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: scale,
            b: tmp,
            d: scale,
        });
        // The quadratic estimate, `k2 + (k1 + k0 neg) neg`.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: K0.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: tmp,
            b: neg,
            d: t,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: K1.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: tmp,
            b: t,
            d: est,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: est,
            b: neg,
            d: t,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: K2.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: tmp,
            b: t,
            d: est,
        });
        // `t = 1 + neg est; est += est t`, one step per element width.
        for _ in 0..steps.max(1) {
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: neg,
                b: est,
                d: t,
            });
            role.push(MirOp::LaneConst {
                lreg: tmp,
                bits: 1.0f32.to_bits(),
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: tmp,
                b: t,
                d: t,
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: est,
                b: t,
                d: t,
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: est,
                b: t,
                d: est,
            });
        }
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: est,
            b: scale,
            d: est,
        });
        // `copysgn(est, y)`.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: ABS,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: est,
            b: tmp,
            d: est,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: SIGN,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: la,
            b: tmp,
            d: t,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitOr,
            a: est,
            b: t,
            d: est,
        });
        role.push(MirOp::Sfpstore {
            lreg: est,
            reg: out,
            at: row,
            dtype,
        });
    }
}

/// `log2 x` in the lane: `src/unfold.rs`'s body (Juffa's reduction, the LLK's
/// degree-9 `log1p` chain, one `log2 e` multiply). The exponent/mantissa split
/// is the lane word's own fields, so no `bitcast` to `i32` has to name a width.
fn log2_body(
    role: &mut Vec<MirOp>,
    src: Dst,
    out: Dst,
    rows: &[u32],
    la: LReg,
    dtype: crate::ir::DType,
) {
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
    let (e, m, s, r, p, cc) = (LReg(2), LReg(3), LReg(4), LReg(5), LReg(6), LReg(7));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(MirOp::Sfpload {
            lreg: la,
            reg: src,
            at: row,
            dtype,
        });
        // `e = (bits(x) - bits(0.75)) & 0xff80_0000` is `k << 23`, and
        // `m = bits(x) - e` is the mantissa as a float in `[0.75, 1.5)`.
        role.push(MirOp::LaneConst {
            lreg: cc,
            bits: C75,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a: la,
            b: cc,
            d: e,
        });
        role.push(MirOp::LaneConst {
            lreg: cc,
            bits: EMASK,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: e,
            b: cc,
            d: e,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::ISub,
            a: la,
            b: e,
            d: m,
        });
        role.push(MirOp::LaneConst {
            lreg: cc,
            bits: 1.0f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: m,
            b: cc,
            d: m,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: m,
            b: m,
            d: s,
        });
        role.push(MirOp::LaneConst {
            lreg: r,
            bits: 0xbd49_6000,
        });
        for c in COEFFS {
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: r,
                b: m,
                d: p,
            });
            role.push(MirOp::LaneConst { lreg: cc, bits: c });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: p,
                b: cc,
                d: r,
            });
        }
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: r,
            b: s,
            d: r,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: r,
            b: m,
            d: r,
        });
        // `e * 2^-23` is exactly `k`.
        for op in
            cast_lanes(crate::ir::DType::I32, crate::ir::DType::F32, e, cc, p).unwrap_or_default()
        {
            role.push(op);
        }
        role.push(MirOp::LaneConst {
            lreg: p,
            bits: TWO_M23,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: cc,
            b: p,
            d: cc,
        });
        role.push(MirOp::LaneConst {
            lreg: p,
            bits: std::f32::consts::LOG2_E.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: r,
            b: p,
            d: r,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: cc,
            b: r,
            d: cc,
        });
        role.push(MirOp::Sfpstore {
            lreg: cc,
            reg: out,
            at: row,
            dtype,
        });
    }
}

/// `sin x`/`cos x` in the lane: `src/unfold.rs`'s reduction and Taylor cores,
/// with the quadrant taken from the integer `n`. The `i32` casts it spells are
/// `SFPCAST`s on the lane word, so the body is one sequence for every dtype.
///
/// `la` is the input and lane 1 the result; the other six lanes are scratch.
fn sin_cos_body(
    role: &mut Vec<MirOp>,
    src: Dst,
    out: Dst,
    rows: &[u32],
    la: LReg,
    cos: bool,
    dtype: crate::ir::DType,
) -> Result<(), ttStatus> {
    const MAGIC: f32 = 12_582_912.0;
    const SIN: [f32; 5] = [
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
    ];
    const COS: [f32; 5] = [
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
    ];
    let pio2_hi = f32::from_bits((std::f64::consts::FRAC_PI_2 as f32).to_bits() & !0xfff);
    let pio2_lo = (std::f64::consts::FRAC_PI_2 - f64::from(pio2_hi)) as f32;
    let zero = LReg(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16);
    let (n, nf, s, r, rest, tmp) = (LReg(2), LReg(3), LReg(4), LReg(5), LReg(6), LReg(7));
    debug_assert!(la.0 < 2, "the body's scratch lanes start at 2");
    for &row in rows {
        role.push(MirOp::Sfpload {
            lreg: la,
            reg: src,
            at: row,
            dtype,
        });
        // `t = x 2/pi + magic`, `nf = t - magic`: `nf` is the rounded count.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: std::f32::consts::FRAC_2_PI.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: la,
            b: tmp,
            d: nf,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: MAGIC.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: nf,
            b: tmp,
            d: nf,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: nf,
            b: tmp,
            d: nf,
        });
        // `n = (i32)nf`, kept for the quadrant.
        for op in cast_lanes(crate::ir::DType::F32, crate::ir::DType::I32, nf, n, rest)? {
            role.push(op);
        }
        // `r = x - nf hi - nf lo`, the two-limb `pi/2` so `|r| <= pi/4`.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: pio2_hi.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: nf,
            b: tmp,
            d: rest,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: la,
            b: rest,
            d: r,
        });
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: pio2_lo.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: nf,
            b: tmp,
            d: rest,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Sub,
            a: r,
            b: rest,
            d: r,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: r,
            b: r,
            d: s,
        });
        // `sin_core` (`rest`), then `sin_r = r sin_core` back into `rest`.
        role.push(MirOp::LaneConst {
            lreg: rest,
            bits: SIN[4].to_bits(),
        });
        for coeff in SIN[..4].iter().rev() {
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: rest,
                b: s,
                d: tmp,
            });
            role.push(MirOp::LaneConst {
                lreg: nf,
                bits: coeff.to_bits(),
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: tmp,
                b: nf,
                d: rest,
            });
        }
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: rest,
            b: s,
            d: tmp,
        });
        role.push(MirOp::LaneConst {
            lreg: nf,
            bits: 1.0f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: tmp,
            b: nf,
            d: rest,
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: r,
            b: rest,
            d: rest,
        });
        // `cos_core` (`tmp`, with `la` as its scratch): `n` is still live here.
        role.push(MirOp::LaneConst {
            lreg: tmp,
            bits: COS[4].to_bits(),
        });
        for coeff in COS[..4].iter().rev() {
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Mul,
                a: tmp,
                b: s,
                d: la,
            });
            role.push(MirOp::LaneConst {
                lreg: nf,
                bits: coeff.to_bits(),
            });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::Add,
                a: la,
                b: nf,
                d: tmp,
            });
        }
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: tmp,
            b: s,
            d: la,
        });
        role.push(MirOp::LaneConst {
            lreg: nf,
            bits: 1.0f32.to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Add,
            a: la,
            b: nf,
            d: tmp,
        });
        // The quadrant: `q = n & 3` in `r`, `low = q & 1` in `n`, `odd` in `nf`.
        role.push(MirOp::LaneConst { lreg: nf, bits: 3 });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: n,
            b: nf,
            d: r,
        });
        role.push(MirOp::LaneConst { lreg: nf, bits: 1 });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: r,
            b: nf,
            d: n,
        });
        sfp_gt(role, n, zero, nf);
        // `neg = ((q + cos) >> 1) & 1 != 0`, each `1` fresh: `SFPSHFT` consumes
        // its amount lane, and `SFPIADD` moves one operand into its
        // destination, so `q` is copied into `n` first rather than added in
        // place.
        if cos {
            role.push(MirOp::LaneConst { lreg: la, bits: 1 });
            role.push(MirOp::BinarySfp {
                op: BinarySfpOp::IAdd,
                a: r,
                b: la,
                d: n,
            });
        } else {
            role.push(MirOp::SfpMov { a: r, d: n });
        }
        role.push(MirOp::LaneConst { lreg: la, bits: 1 });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Shr,
            a: n,
            b: la,
            d: n,
        });
        role.push(MirOp::LaneConst { lreg: la, bits: 1 });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::BitAnd,
            a: n,
            b: la,
            d: n,
        });
        sfp_gt(role, n, zero, n);
        // `base = odd ? odd_core: even_core`, then `out = neg ? -base: base`.
        let (odd_core, even_core) = if cos { (rest, tmp) } else { (tmp, rest) };
        sfp_select(role, nf, odd_core, even_core, r);
        role.push(MirOp::LaneConst {
            lreg: la,
            bits: (-1.0f32).to_bits(),
        });
        role.push(MirOp::BinarySfp {
            op: BinarySfpOp::Mul,
            a: r,
            b: la,
            d: s,
        });
        sfp_select(role, n, s, r, r);
        role.push(MirOp::Sfpstore {
            lreg: r,
            reg: out,
            at: row,
            dtype,
        });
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
fn mul_int_body(role: &mut Vec<MirOp>) {
    const SHFT_ARITHMETIC: u32 = 2;
    const IADD_CC_NONE: u32 = 4;
    let a = LReg(0);
    let amount = LReg(1);
    let b = LReg(2);
    let cross1 = LReg(3);
    let lo = LReg(4);
    let hi = LReg(5);
    let b_shifted = LReg(6);
    let cross0 = LReg(7);
    role.push(MirOp::LaneConst {
        lreg: amount,
        bits: (-23i32) as u32,
    });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount,
        a,
        d: cross1,
    });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount,
        a: b,
        d: b_shifted,
    });
    role.push(MirOp::SfpMul24 {
        upper: false,
        a,
        b,
        d: lo,
    });
    role.push(MirOp::SfpMul24 {
        upper: true,
        a,
        b,
        d: hi,
    });
    role.push(MirOp::SfpMul24 {
        upper: false,
        a: cross1,
        b,
        d: cross0,
    });
    role.push(MirOp::SfpMul24 {
        upper: false,
        a,
        b: b_shifted,
        d: cross1,
    });
    // `SFPIADD` adds into its destination (tt-metal's `SFPIADD(0, L6, L5,
    // CC_NONE)`); the lane form is used rather than `BinarySfp`'s `IAdd`
    // because that one moves `b` into `d` first, which would destroy `a` when
    // `d` names it.
    role.push(MirOp::SfpIadd {
        imm: 0,
        a: cross0,
        d: hi,
        mod1: IADD_CC_NONE,
    });
    role.push(MirOp::SfpIadd {
        imm: 0,
        a: cross1,
        d: hi,
        mod1: IADD_CC_NONE,
    });
    role.push(MirOp::LaneConst {
        lreg: b_shifted,
        bits: 23,
    });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount: b_shifted,
        a: hi,
        d: hi,
    });
    role.push(MirOp::SfpIadd {
        imm: 0,
        a: hi,
        d: lo,
        mod1: IADD_CC_NONE,
    });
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
fn mod_body(role: &mut Vec<MirOp>) {
    // Mode words from the vendored `sfpi_constants.h` (Blackhole).
    const IADD_ARG_IMM: u32 = 1;
    const IADD_CC_NONE: u32 = 4;
    const SHFT_ARITHMETIC: u32 = 2;
    const CAST_SM32_TO_FP32_RNE: u32 = 0;
    /// `MantissaMode::FractionOnly` (`SFPEXMAN_MOD1_PAD9`).
    const EXMAN_FRACTION_ONLY: u32 = 1;
    const STOCHRND_FP32_TO_UINT16: u32 = 6;
    let one = LReg(tt_isa::arch::blackhole::sfpu::LREG_ONE as u16);
    // The lanes the body names. `a` stays untouched to the end: the sign of
    // the dividend is the sign of the result.
    let a = LReg(0);
    let b = LReg(1);
    let p = LReg(2);
    let x = LReg(3);
    let y = LReg(4);
    let s = LReg(5);
    let t = LReg(6);
    let u = LReg(7);

    // |a| and |b| in two's complement. `INT_MIN` keeps its `0x8000_0000`,
    // which the sign-magnitude cast below reads as `-0.0`.
    role.push(MirOp::SfpAbs { mod1: 0, a, d: p });
    role.push(MirOp::SfpAbs {
        mod1: 0,
        a: b,
        d: b,
    });
    // The magnitudes as FP32. The cast reads the bits as a sign-magnitude
    // integer, so a magnitude of 2^31 becomes `-0.0`; the compare is
    // sign-magnitude too (`-0.0 < +0.0`), so that lane is replaced by 2^31.
    role.push(MirOp::SfpCast {
        mod1: CAST_SM32_TO_FP32_RNE,
        a: p,
        d: x,
    });
    role.push(MirOp::SfpCast {
        mod1: CAST_SM32_TO_FP32_RNE,
        a: b,
        d: y,
    });
    role.push(MirOp::LaneConst {
        lreg: s,
        bits: 2147483648.0f32.to_bits(),
    });
    role.push(MirOp::LaneConst { lreg: u, bits: 0 });
    sfp_lt(role, x, u, t);
    sfp_select(role, t, s, x, x);
    sfp_lt(role, y, u, t);
    sfp_select(role, t, s, y, y);
    // `inv = approx_recip(b)`, then one Newton step `inv *= (2 - b * inv)`,
    // which is `e = 1 - b * inv` and `inv = e * inv + inv`. The negated product
    // is a complement-sign move into a lane of its own: `SFPMAD` has no mode
    // that negates the product.
    role.push(MirOp::SfpArecip {
        mod1: 0,
        a: y,
        d: s,
    });
    role.push(MirOp::UnarySfp {
        op: UnarySfpOp::Neg,
        a: s,
        d: t,
    });
    role.push(MirOp::SfpMad {
        mod1: 0,
        a: t,
        b: y,
        c: one,
        d: t,
    });
    role.push(MirOp::SfpMad {
        mod1: 0,
        a: t,
        b: s,
        c: s,
        d: s,
    });
    // `q = a * inv + 2^33`: the alignment factor puts the quotient in the
    // mantissa's top bits, which `SFPEXMAN` then extracts as an integer.
    role.push(MirOp::LaneConst {
        lreg: t,
        bits: 8589934592.0f32.to_bits(),
    });
    role.push(MirOp::SfpMad {
        mod1: 0,
        a: x,
        b: s,
        c: t,
        d: u,
    });
    role.push(MirOp::SfpExman {
        mod1: EXMAN_FRACTION_ONLY,
        a: u,
        d: u,
    });
    // `qb = (q << 10) * b` in the low 23 bits of the product, then the
    // approximate remainder `r = a - qb`.
    role.push(MirOp::SfpMul24 {
        upper: false,
        a: u,
        b,
        d: t,
    });
    role.push(MirOp::LaneConst { lreg: x, bits: 10 });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount: x,
        a: t,
        d: t,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::ISub,
        a: p,
        b: t,
        d: t,
    });
    // The correction the reciprocal's error left: `|r| / b` rounded to a
    // 16-bit integer, multiplied back out as a 32-bit product assembled from
    // two 23-bit halves and `b >> 23`.
    role.push(MirOp::SfpAbs {
        mod1: 0,
        a: t,
        d: x,
    });
    role.push(MirOp::SfpCast {
        mod1: CAST_SM32_TO_FP32_RNE,
        a: x,
        d: x,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::Mul,
        a: x,
        b: s,
        d: x,
    });
    role.push(MirOp::SfpStochRnd {
        mod1: STOCHRND_FP32_TO_UINT16,
        a: x,
        d: y,
    });
    role.push(MirOp::SfpMul24 {
        upper: false,
        a: y,
        b,
        d: p,
    });
    role.push(MirOp::SfpMul24 {
        upper: true,
        a: y,
        b,
        d: x,
    });
    role.push(MirOp::LaneConst {
        lreg: s,
        bits: (-23i32) as u32,
    });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount: s,
        a: b,
        d: u,
    });
    role.push(MirOp::SfpMul24 {
        upper: false,
        a: y,
        b: u,
        d: u,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::IAdd,
        a: x,
        b: u,
        d: u,
    });
    role.push(MirOp::LaneConst { lreg: s, bits: 23 });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount: s,
        a: u,
        d: u,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::IAdd,
        a: p,
        b: u,
        d: u,
    });
    // `signed_tmp = (tmp ^ r_sign) - r_sign`, with the arithmetic shift's
    // `0`/`-1` mask, then `r -= signed_tmp`.
    role.push(MirOp::LaneConst {
        lreg: s,
        bits: (-31i32) as u32,
    });
    role.push(MirOp::SfpShft {
        mod1: SHFT_ARITHMETIC,
        amount: s,
        a: t,
        d: x,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::BitXor,
        a: u,
        b: x,
        d: u,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::ISub,
        a: u,
        b: x,
        d: x,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::ISub,
        a: t,
        b: x,
        d: x,
    });
    // Clamp into `[0, b)`: `if (r < 0 && (r - 1) < 0) r += b; else if (r >= b)
    // r -= b;`. The second test sees the `r` the first branch may have
    // updated, exactly as `v_elseif` does.
    role.push(MirOp::LaneConst { lreg: u, bits: 0 });
    sfp_lt(role, x, u, y);
    role.push(MirOp::SfpIadd {
        imm: (-1i32 & 0xfff) as u32,
        a: x,
        d: s,
        mod1: IADD_ARG_IMM | IADD_CC_NONE,
    });
    sfp_lt(role, s, u, u);
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::BitAnd,
        a: y,
        b: u,
        d: y,
    });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::IAdd,
        a: x,
        b,
        d: s,
    });
    sfp_select(role, y, s, x, x);
    sfp_ge(role, x, b, y);
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::ISub,
        a: x,
        b,
        d: s,
    });
    sfp_select(role, y, s, x, x);
    // `fmod`'s sign: the result has the dividend's sign (`checked_rem`'s,
    // RISC-V's `rem`).
    role.push(MirOp::LaneConst { lreg: s, bits: 0 });
    sfp_lt(role, a, s, y);
    role.push(MirOp::LaneConst { lreg: t, bits: 0 });
    role.push(MirOp::BinarySfp {
        op: BinarySfpOp::ISub,
        a: t,
        b: x,
        d: s,
    });
    sfp_select(role, y, s, x, x);
}

/// The `Dst` rows an SFPU body walks. An instruction covers 32 lanes, two
/// 16-element rows, so a tile is its 64 rows two at a time. A row lives in the
/// first row pair only — 32 elements in rows 0 and 1. A column has no lane layout
/// yet: its 32 elements sit in one lane column, which the lane bodies do not walk.
fn sfp_rows(shape: RegShape, at: OpId) -> Result<Vec<u32>, ttStatus> {
    Ok(match shape {
        RegShape::Tile => (0..DST_ROWS).step_by(2).collect(),
        // One `SFPLOAD` covers four `Dst` rows × eight columns (even or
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
            eprintln!(
                "libskamandros: {}: lane body at {at} over {shape:?}: a scalar has no Dst row",
                ttStatus::TT_ERROR_SCALAR_NO_ROWS
            );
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

fn rows_of(shape: RegShape, at: OpId) -> Result<u32, ttStatus> {
    match shape {
        RegShape::Scalar => {
            let _ = at;
            eprintln!(
                "libskamandros: {}: rows at {at} over {shape:?}: a scalar occupies no Dst row",
                ttStatus::TT_ERROR_SCALAR_NO_ROWS
            );
            Err(ttStatus::TT_ERROR_SCALAR_NO_ROWS)
        }
        RegShape::Row | RegShape::Column => Ok(2),
        RegShape::Tile => Ok(DST_ROWS),
        // A run would walk `m` row pairs, but no datapath reads one yet.
        RegShape::RowRun { .. } => {
            let _ = at;
            eprintln!(
                "libskamandros: {}: rows at {at} over {shape:?}: a run has no Dst row walk",
                ttStatus::TT_TODO_ACCESS_SHAPE
            );
            Err(ttStatus::TT_TODO_ACCESS_SHAPE)
        }
        // A block's pages are tiles: one page per call.
        RegShape::Block { .. } => Ok(DST_ROWS),
    }
}

/// The `Dst` register a value lives in. A bitcast has no home of its own, so
/// the caller passes the owning definition ([`owner`]).
fn dst_reg(alloc: &Alloc, value: OpId) -> Result<Dst, ttStatus> {
    match alloc.place_of(value) {
        Some(reg) => Ok(reg),
        None => Err(crate::status::internal_bug(format_args!(
            "lower: value {value} has no `Dst`"
        ))),
    }
}

/// The machine IR's id of a cb. The cb ids were minted by `prepare`, which
/// also bounds their count by the interface table's.
fn cb_id(cb: Cb) -> Cb {
    cb
}

/// One copy of a mover segment: the parameter-side byte offset evaluated into a
/// RISC-V register, then the NoC request itself — one request, or one per lane
/// when the index names a base per element.
/// One cb block the reader can fetch as channel runs instead of page by page.
#[derive(Clone, Copy)]
struct StripLayout {
    /// Pages the block moves (`Op::Cb::block`).
    pages: u32,
    /// Pages of the block on every channel that has one: `pages / banks`. A
    /// block whose pages are not a multiple of the banks leaves the remainder
    /// (`pages % banks`) on the first channels, one more page each.
    per_channel: u32,
    /// The open device's enabled DRAM channels. The layout is realized in the
    /// lowering, which reads this from the device, so it is the same count the
    /// launch's argument table names and the mover's page-to-channel step uses.
    banks: u32,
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
struct Strips {
    layouts: BTreeMap<OpId, StripLayout>,
    /// The copy of page 0, which carries the block's first tensor page.
    heads: BTreeMap<OpId, Strip>,
    /// The copies of pages 1..pages, whose requests the head issues.
    tails: BTreeSet<OpId>,
}

/// The head of one block: where the block starts and how far it runs.
struct Strip {
    cb: OpId,
    src: OpId,
    head: OpId,
    first: OpId,
    layout: StripLayout,
}

/// Is every page of `pages` written by a reader `copy` naming `cb`, with the
/// pages' tensor indices consecutive from page 0's? Only then is a channel's
/// pages one contiguous DRAM run.
///
/// The checks are all refusals to guess: a copy with a span, a non-constant cb
/// page, a page written twice or missing, a source index that is not the last
/// page plus one, or a consumer whose page is not a constant inside the block
/// all leave the block to the page-by-page path.
fn strip_run(k: &Kernel, cb: OpId, pages: u32, banks: u32) -> Option<Strip> {
    let mut writes: BTreeMap<u32, (OpId, OpId)> = BTreeMap::new();
    let mut src: Option<OpId> = None;
    for (at, op) in k.ops() {
        match *op {
            Op::Copy {
                dst,
                src: parameter,
                dst_offset,
                src_offset,
                shape,
                span,
                ..
            } if dst == cb && matches!(*k.at(parameter), Op::Param { .. }) => {
                if !span.is_whole() || !matches!(access_shape(shape), Ok(RegShape::Tile)) {
                    return None;
                }
                let Some(page) = k.const_i32(dst_offset) else {
                    return None;
                };
                let page = u32::try_from(page).ok()?;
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
            Op::Copy {
                src: buffer,
                src_offset,
                ..
            } if buffer == cb => {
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
    Some(Strip {
        cb,
        src,
        head,
        first,
        layout: StripLayout {
            pages,
            per_channel: pages / banks,
            banks,
        },
    })
}

/// The cb page a tensor page of a stripped block lands on: the block is laid
/// out channel-major, each channel's pages contiguous from its first slot and
/// in block order. The mapping is relative to the block, so it does not depend
/// on the block's first tensor page (any `banks` consecutive pages cover every
/// channel once).
fn strip_slot(layout: &StripLayout, page: u32) -> u32 {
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
fn param_elements(k: &Kernel, param: OpId) -> Option<u64> {
    let Op::Param { shape, .. } = *k.at(param) else {
        return None;
    };
    let dims = k.dims(shape).ok()?;
    Some(dims.iter().map(|&dim| u64::from(dim)).product())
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
pub(crate) fn check_param_pages(k: &Kernel) -> Result<(), ttStatus> {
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
            Iv {
                lo: v,
                hi: v,
                exact: true,
            }
        }

        fn is_point(&self) -> bool {
            self.lo == self.hi
        }

        fn union(self, other: Iv) -> Iv {
            Iv {
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
                exact: self.exact && other.exact,
            }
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
                // bound: stop and leave the index unverified, loudly.
                eprintln!(
                    "libskamandros: bound analysis recursed past 256 levels at {value}; the page index is left unverified"
                );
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
                Op::Const {
                    dtype: DType::I32,
                    bits,
                } => Some(Iv::point(i64::from(bits as i32))),
                Op::Loop { .. } => self.induction.get(&value).copied(),
                // A tile's coordinate is in `0..extent-1` when the program's
                // `grid` line is constant, which is every band kernel this
                // library emits: a page base of the form `%site * pages` is
                // bounded, not unknown. Without this a band program's every
                // page index was left unverified and counted.
                Op::GridCoord { axis } => {
                    let (gx, gy) = self.grid?;
                    let extent = if axis == 0 { gx } else { gy };
                    Some(Iv {
                        lo: 0,
                        hi: extent - 1,
                        exact: true,
                    })
                }
                // A comparison's value is a boolean word.
                Op::Binary {
                    op:
                        BOp::Cmplt | BOp::Cmpgt | BOp::Cmpge | BOp::Eq | BOp::NotEq | BOp::And | BOp::Or,
                    ..
                } => Some(Iv {
                    lo: 0,
                    hi: 1,
                    exact: self.truth(value) == Some(true) || self.truth(value) == Some(false),
                }),
                // A select is one of its arms: their union, and when the
                // condition's truth follows from the arms' intervals (the band
                // prologue's `sel(site < rem, site, rem)` with `rem` a
                // constant) it is just the arm taken.
                Op::Select {
                    cond,
                    if_true,
                    if_false,
                } => match self.truth(cond) {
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
                        BOp::Add => Some(Iv {
                            lo: a.lo.checked_add(b.lo)?,
                            hi: a.hi.checked_add(b.hi)?,
                            exact: a.exact && b.exact && (a.is_point() || b.is_point()),
                        }),
                        BOp::Sub => Some(Iv {
                            lo: a.lo.checked_sub(b.hi)?,
                            hi: a.hi.checked_sub(b.lo)?,
                            exact: a.exact && b.exact && (a.is_point() || b.is_point()),
                        }),
                        BOp::Mul => {
                            let products = [
                                a.lo.checked_mul(b.lo)?,
                                a.lo.checked_mul(b.hi)?,
                                a.hi.checked_mul(b.lo)?,
                                a.hi.checked_mul(b.hi)?,
                            ];
                            Some(Iv {
                                lo: *products.iter().min()?,
                                hi: *products.iter().max()?,
                                exact: a.exact && b.exact && (a.is_point() || b.is_point()),
                            })
                        }
                        // A non-negative dividend and a positive divisor: the
                        // quotient's ends are the ends' quotients, and a
                        // remainder never reaches the divisor.
                        BOp::Div if a.lo >= 0 && b.lo > 0 => Some(Iv {
                            lo: a.lo.checked_div(b.lo)?,
                            hi: a.hi.checked_div(b.hi)?,
                            exact: a.exact && b.exact && b.is_point(),
                        }),
                        BOp::Mod if a.lo >= 0 && b.lo > 0 => Some(Iv {
                            lo: 0,
                            hi: a.hi.checked_rem(b.hi)?.min(b.hi - 1),
                            exact: a.exact && b.exact && b.is_point() && a.is_point(),
                        }),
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
        fn refine(
            &self,
            cond: OpId,
            arm: OpId,
            taken: bool,
            (mut lo, mut hi): (i64, i64),
        ) -> (i64, i64) {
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
            let name = self
                .k
                .names
                .get(&value)
                .map(String::as_str)
                .map(|name| format!(" %{name}"))
                .unwrap_or_default();
            match interval {
                Some(iv) => eprintln!(
                    "libskamandros:   {}{value}{name} {:?} bound {:#?}",
                    "  ".repeat(depth),
                    self.k.at(value),
                    (iv.lo, iv.hi, iv.exact)
                ),
                None => eprintln!(
                    "libskamandros:   {}{value}{name} {:?} bound None",
                    "  ".repeat(depth),
                    self.k.at(value)
                ),
            }
            if depth >= 8 {
                return;
            }
            match *self.k.at(value) {
                Op::Binary { a, b, .. } => {
                    self.trace(a, depth + 1);
                    self.trace(b, depth + 1);
                }
                Op::Select {
                    if_true, if_false, ..
                } => {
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
            let Op::Loop { bound, .. } = *k.at(*loop_op) else {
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
            let Op::Loop { bound, .. } = *k.at(*loop_op) else {
                continue;
            };
            // A loop's trip index is in `0..trips-1`. A literal bound is the
            // usual case; a band loop's bound is `%per = base + (site < rem)`,
            // which is not a literal but has a known upper end, and using it
            // is sound. Without this every band loop's induction was unknown
            // and so was every page index it fed.
            let base = Ctx {
                k,
                induction: &induction,
                grid,
                guards: Vec::new(),
            };
            let upper = match k.const_i32(bound) {
                Some(trips) if trips >= 0 => Some(i64::from(trips)),
                Some(_) => None,
                None => base.bounds(bound).map(|iv| iv.hi),
            };
            if let Some(upper) = upper.filter(|&hi| hi >= 1) {
                induction.insert(
                    *loop_op,
                    Iv {
                        lo: 0,
                        hi: upper - 1,
                        exact: true,
                    },
                );
            }
        }
        let ctx = Ctx {
            k,
            induction: &induction,
            grid,
            guards: guards_of(k, loops),
        };
        let name = |param: OpId| {
            k.names
                .get(&param)
                .map(String::as_str)
                .map(|name| format!("%{name}"))
                .unwrap_or_else(|| format!("%{param}"))
        };
        let Some(last) = ctx.bounds(offset) else {
            *unfolded += 1;
            if std::env::var_os("SKAM_LOG_FOLD").is_some() {
                eprintln!(
                    "libskamandros: unfolded page index: parameter {} at op {at}, offset {} = {:?}",
                    name(param),
                    offset,
                    k.at(offset),
                );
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
            eprintln!(
                "libskamandros: page index: parameter {} at op {at} bound {:#?} (inexact, in range)",
                name(param),
                (last.lo, last.hi)
            );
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
            Op::Loop { .. } => loops.push(at),
            Op::EndLoop => {
                loops.pop();
            }
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape,
                ..
            } => {
                let (param, offset) = if k.is_buffer(dst) && k.is_param(src) {
                    (src, src_offset)
                } else if k.is_param(dst) && k.is_buffer(src) {
                    (dst, dst_offset)
                } else {
                    continue;
                };
                let moved = match crate::ir::access_shape(shape)? {
                    RegShape::Tile => 1,
                    RegShape::Block { m, n } => i64::from(m) * i64::from(n),
                    // A row or column index names a row inside a page, not a
                    // page: `narrow_pair` divides it by the page's rows.
                    _ => continue,
                };
                check_one(k, at, param, offset, moved, &loops, &mut unfolded, grid)?;
            }
            Op::Load {
                buffer,
                offset,
                shape,
                ..
            } if k.is_param(buffer) => {
                let moved = match crate::ir::access_shape(shape)? {
                    RegShape::Tile => 1,
                    RegShape::Block { m, n } => i64::from(m) * i64::from(n),
                    _ => continue,
                };
                check_one(k, at, buffer, offset, moved, &loops, &mut unfolded, grid)?;
            }
            _ => {}
        }
    }
    if unfolded > 0 {
        eprintln!(
            "libskamandros: {unfolded} parameter page index(es) did not fold; they are left to the runtime address"
        );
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
        let Op::Cb {
            dtype,
            page,
            len: pages,
            ..
        } = *op
        else {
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
            let pages_of = param_pages(k, strip.src).ok_or_else(|| {
                crate::status::internal_bug("lower: a stripped parameter has no constant extent")
            })?;
            let end = first
                .checked_add(pages)
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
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
        strips.heads.insert(
            strip.head,
            Strip {
                cb: strip.cb,
                src: strip.src,
                head: strip.head,
                first: strip.first,
                layout: strip.layout,
            },
        );
        for (at, op) in k.ops() {
            let page = match *op {
                Op::Load { buffer, offset, .. } | Op::Store { buffer, offset, .. }
                    if buffer == strip.cb =>
                {
                    k.const_i32(offset)
                }
                Op::Copy {
                    src: buffer,
                    src_offset,
                    ..
                } if buffer == strip.cb => k.const_i32(src_offset),
                _ => None,
            };
            if let Some(page) = page {
                let page = u32::try_from(page)
                    .map_err(|_| crate::status::internal_bug("lower: a negative cb page"))?;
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
        let id = rewritten.insert_before(
            at,
            Op::Const {
                dtype: DType::I32,
                bits: slot,
            },
        );
        match &mut rewritten.ops[at].op {
            Op::Load { offset, .. } => *offset = id,
            Op::Store { offset, .. } => *offset = id,
            Op::Copy { src_offset, .. } => *src_offset = id,
            _ => {
                return Err(crate::status::internal_bug(
                    "lower: a cb page remap landed on an op without that page",
                ));
            }
        }
    }
    // The page copies the head replaces: every reader copy of the block except
    // the one for page 0.
    for (at, op) in k.ops() {
        let Op::Copy {
            dst,
            dst_offset,
            span,
            ..
        } = *op
        else {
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

/// The residue modulo `modulus` of a value that folds enough to have one: a
/// constant, an add/sub of residues, or a product with a zero residue. A page
/// index times 32 gives zero, so `page * 32 + row` proves its row even when
/// the page is a loop value; a value the fold cannot reach returns `None`.
fn const_residue(k: &Kernel, value: OpId, modulus: i32) -> Option<i32> {
    if let Some(v) = k.const_i32(value) {
        return Some(v.rem_euclid(modulus));
    }
    match *k.op(value)? {
        Op::Binary { op: BOp::Add, a, b } => Some(
            (const_residue(k, a, modulus)? + const_residue(k, b, modulus)?).rem_euclid(modulus),
        ),
        Op::Binary { op: BOp::Sub, a, b } => Some(
            (const_residue(k, a, modulus)? - const_residue(k, b, modulus)?).rem_euclid(modulus),
        ),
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

#[allow(clippy::too_many_arguments)]
fn copy_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut MachineKernel,
    core: Core,
    _at: OpId,
    dst: OpId,
    src: OpId,
    dst_offset: OpId,
    src_offset: OpId,
    access: [Dim; 2],
    span: Span,
) -> Result<(), ttStatus> {
    let inbound = core == Core::Reader;
    let (buffer, argument, offset, page_offset) = if inbound {
        (dst, src, src_offset, dst_offset)
    } else {
        (src, dst, dst_offset, src_offset)
    };
    let dtype = match *k.at(buffer) {
        Op::Cb { dtype, .. } => dtype,
        _ => {
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: {buffer} is {:?}, not a cb",
                ttStatus::TT_ERROR_NOT_A_BUFFER,
                k.at(buffer)
            );
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let cb = *plan
        .cb
        .get(&buffer)
        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let index = *param.get(&argument).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    // The index is in access units, so one step is the unit's bytes: the
    // request's length (`bytes`). [`interleaved_address`] derives the parameter
    // page and the byte inside it from the index. A packed unit is a whole tile
    // with its exponent block (bf8) or forced exponent (bf4); every other
    // dtype's unit is `elements * bytes` even when the unit is a row run, which
    // has no `RegShape` of its own.
    let bytes = if dtype.is_packed() {
        crate::ir::unit_of(access, dtype)?.2
    } else {
        (access[0] * access[1])
            .checked_mul(dtype.bytes())
            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?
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
    let unit = crate::ir::access_shape(access)?;
    let page_shape = match *k.at(buffer) {
        Op::Cb { page, .. } => page,
        _ => {
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: {buffer} is {:?} at the page match, not a cb",
                ttStatus::TT_ERROR_NOT_A_BUFFER,
                k.at(buffer)
            );
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let (page_unit, _, page_bytes) = crate::ir::unit_of(page_shape, dtype)?;
    let block = *plan
        .arg_block
        .get(index as usize)
        .ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    // A row run gathers its `m` rows as two face runs. The rows must share one
    // 16-row face band: the first halves of a band are contiguous, but a run
    // that ends in the next band is not one run per face. The start row is the
    // low five bits of the parameter index (a page is 32 rows), folded here so
    // `page * 32 + row` proves its row even when the page is a loop value.
    if let RegShape::RowRun { m } = unit {
        if lanes != 1 {
            let _ = (src, dst, lanes);
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: a row run names one base, not {lanes} lanes",
                ttStatus::TT_TODO_MULTI_LANE
            );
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
            eprintln!(
                "libskamandros: {}: copy of {src} -> {dst}: row run {m},32 at row {row} crosses a 16-row face band",
                ttStatus::TT_ERROR_ACCESS_SHAPE
            );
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
    let requests = RequestPlan::setup(&mut ops, block, bytes);
    let planned = Some(&requests);
    // `cores <span>` says which cores issue the request. It is a runtime test over
    // this core's own coordinate, because the program is one text; a whole-grid
    // span emits no test at all, which is what every copy that does not name one
    // gets. See [`span_cond`].
    let inside = span_cond(k, &plan, &param, &loops, &m.cbs, &mut ops, &mut pool, span)?;
    if let Some(cond) = inside {
        ops.push(MirOp::IfNonZero { cond });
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
                    let n = u32::try_from(n)
                        .ok()
                        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
                    Some(
                        n.checked_mul(page_bytes)
                            .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?,
                    )
                }
                _ => None,
            },
            None => None,
        }
    };
    if lanes == 1 {
        scalar_with(
            k,
            &mut ops,
            param,
            loops,
            offset,
            value,
            &mut pool,
            &MOVER_INDEX,
            plan,
            &m.cbs,
        )?;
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
                    scalar_with(
                        k,
                        &mut ops,
                        param,
                        loops,
                        page_offset,
                        lane,
                        &mut pool,
                        &MOVER_INDEX,
                        plan,
                        &m.cbs,
                    )?;
                    Some(lane)
                }
            };
            let narrowed = narrow_pair(
                &mut ops, &mut pool, inbound, cb, block, dtype, page_unit, page_bytes, run, value,
                cb_lane, cb_row, m.target, planned,
            );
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
                scalar_with(
                    k,
                    &mut ops,
                    param,
                    loops,
                    page_offset,
                    off,
                    &mut pool,
                    &MOVER_INDEX,
                    plan,
                    &m.cbs,
                )?;
                let scale = pool.take()?;
                ops.push(MirOp::Li {
                    reg: scale,
                    value: page_bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: off,
                    a: off,
                    b: scale,
                });
                pool.give(scale);
                cb_page_reg = Some(off);
            }
            emit_request(
                &mut ops,
                &mut pool,
                inbound,
                cb,
                block,
                bytes,
                value,
                None,
                None,
                m.target,
                cb_page,
                cb_page_reg,
                planned,
            )?;
            if let Some(off) = cb_page_reg {
                pool.give(off);
            }
        }
    } else {
        let (page, el) = index_page(k, plan, &m.cbs, offset)?;
        // The lane loop is one more nesting level, so it takes the next counter
        // pair: a lane copy deep inside two program loops does not fit.
        let (counter, _) = *MOVER_PAIRS
            .get(loops.len())
            .ok_or(ttStatus::TT_TODO_LOOP_DEPTH)?;
        ops.push(MirOp::Loop { count: lanes });
        // This lane's base: the index page's element, in units of the access.
        let base = pool.take()?;
        let scale = pool.take()?;
        ops.push(MirOp::Li {
            reg: base,
            value: page,
        });
        ops.push(MirOp::Li {
            reg: scale,
            value: el,
        });
        ops.push(MirOp::IArith {
            op: IOp::Mul,
            d: scale,
            a: counter,
            b: scale,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: base,
            a: base,
            b: scale,
        });
        ops.push(MirOp::Lw {
            reg: value,
            base,
            at: 0,
        });
        pool.give(base);
        if matches!(unit, RegShape::Row | RegShape::RowRun { .. }) {
            pool.give(scale);
            let run = match unit {
                RegShape::RowRun { m } => m,
                _ => 1,
            };
            narrow_pair(
                &mut ops,
                &mut pool,
                inbound,
                cb,
                block,
                dtype,
                page_unit,
                page_bytes,
                run,
                value,
                Some(counter),
                None,
                m.target,
                planned,
            )?;
        } else {
            // As in the scalar path, `value` is the tile's unit index: the
            // page and its inside byte are derived in [`interleaved_address`],
            // so no whole-tensor byte offset is formed here.
            pool.give(scale);
            emit_request(
                &mut ops, &mut pool, inbound, cb, block, bytes, value, None, None, m.target, None,
                None, planned,
            )?;
        }
        ops.push(MirOp::EndLoop);
    }
    pool.give(value);
    if inside.is_some() {
        ops.push(MirOp::EndIf);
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
fn strip_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut MachineKernel,
    strip: &Strip,
    access: [Dim; 2],
) -> Result<(), ttStatus> {
    let cb = *plan
        .cb
        .get(&strip.cb)
        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let index = *param.get(&strip.src).ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    let block = *plan
        .arg_block
        .get(index as usize)
        .ok_or(ttStatus::TT_ERROR_COPY_ENDS)?;
    let (dtype, page) = match *k.at(strip.cb) {
        Op::Cb { dtype, page, .. } => (dtype, page),
        _ => return Err(ttStatus::TT_ERROR_NOT_A_BUFFER),
    };
    let (_, _, page_bytes) = unit_of(page, dtype)?;
    let bytes = crate::ir::unit_of(access, dtype)?.2;
    if bytes != page_bytes {
        // A strip moves whole pages; a narrower access is not a long request.
        return Err(crate::status::internal_bug(
            "lower: a stripped block's copy is not one page",
        ));
    }
    let mut ops = Vec::new();
    let mut pool = Pool::new(&MOVER_POOL);
    let target = m.target;
    let first = pool.take()?;
    scalar_with(
        k,
        &mut ops,
        param,
        loops,
        strip.first,
        first,
        &mut pool,
        &MOVER_INDEX,
        plan,
        &m.cbs,
    )?;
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
            ops.push(MirOp::Li {
                reg: step,
                value: channel + at * strip.layout.banks,
            });
            ops.push(MirOp::IArith {
                op: IOp::Add,
                d: value,
                a: first,
                b: step,
            });
            pool.give(step);
            let slot = (strip.layout.base(channel) + at)
                .checked_mul(page_bytes)
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            emit_request(
                &mut ops,
                &mut pool,
                true,
                cb,
                block,
                pages * page_bytes,
                value,
                Some(reg::ZERO),
                None,
                target,
                Some(slot),
                None,
                None,
            )?;
            pool.give(value);
        }
    }
    pool.give(first);
    for op in ops {
        m.push(Core::Reader, op);
    }
    Ok(())
}

fn span_cond(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    span: Span,
) -> Result<Option<u8>, ttStatus> {
    let mut cond: Option<u8> = None;
    for (axis, extent) in [(0u8, span.x), (1u8, span.y)] {
        let Some(extent) = (!matches!(extent, Extent::Whole)).then_some(extent) else {
            continue;
        };
        let mine = pool.take()?;
        ops.push(MirOp::LoadCoord { reg: mine, axis });
        match extent {
            Extent::Whole => unreachable!("a whole extent is skipped"),
            Extent::At(v) => {
                let picked = pool.take()?;
                scalar_with(
                    k,
                    ops,
                    param,
                    loops,
                    v,
                    picked,
                    pool,
                    &MOVER_INDEX,
                    plan,
                    cbs,
                )?;
                ops.push(MirOp::IArith {
                    op: IOp::Eq,
                    d: mine,
                    a: mine,
                    b: picked,
                });
                pool.give(picked);
            }
            Extent::Range(a, b) => {
                // `mine >= a`: the negation of `mine < a`.
                let bound = pool.take()?;
                scalar_with(
                    k,
                    ops,
                    param,
                    loops,
                    a,
                    bound,
                    pool,
                    &MOVER_INDEX,
                    plan,
                    cbs,
                )?;
                let below = pool.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Slt,
                    d: below,
                    a: mine,
                    b: bound,
                });
                pool.give(bound);
                ops.push(MirOp::IArith {
                    op: IOp::Eq,
                    d: below,
                    a: below,
                    b: reg::ZERO,
                });
                // `mine < b`, and the two together.
                let bound = pool.take()?;
                scalar_with(
                    k,
                    ops,
                    param,
                    loops,
                    b,
                    bound,
                    pool,
                    &MOVER_INDEX,
                    plan,
                    cbs,
                )?;
                let above = pool.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Slt,
                    d: above,
                    a: mine,
                    b: bound,
                });
                pool.give(bound);
                ops.push(MirOp::IArith {
                    op: IOp::And,
                    d: below,
                    a: below,
                    b: above,
                });
                pool.give(above);
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: mine,
                    a: below,
                    b: reg::ZERO,
                });
                pool.give(below);
            }
        }
        if let Some(acc) = cond {
            ops.push(MirOp::IArith {
                op: IOp::And,
                d: acc,
                a: acc,
                b: mine,
            });
            pool.give(mine);
        } else {
            cond = Some(mine);
        }
    }
    Ok(cond)
}

/// The byte offsets of an `expand` site's words.
///
/// The first four are the protocol ([`crate::mir::McastSite`]); the rest is the
/// geometry, spilled because a mover has six registers and a span has more
/// terms than that. The fold is once per page — a 2 KiB multicast — so a dozen
/// L1 words cost nothing against it.
const SITE_ARRIVE: u32 = crate::mir::McastSite { base: 0 }.data();
const SITE_CREDIT: u32 = crate::mir::McastSite { base: 0 }.credit();
const SITE_RET: u32 = crate::mir::McastSite { base: 0 }.ret();
const SITE_ONE: u32 = crate::mir::McastSite { base: 0 }.one();
const SITE_MY_X: u32 = 32;
const SITE_MY_Y: u32 = 36;
const SITE_LO_X: u32 = 40;
const SITE_HI_X: u32 = 44;
const SITE_LO_Y: u32 = 48;
const SITE_HI_Y: u32 = 52;
const SITE_LEAD_X: u32 = 56;
const SITE_LEAD_Y: u32 = 60;
const SITE_IS_LEADER: u32 = 64;
const SITE_IS_RECEIVER: u32 = 68;
const SITE_REMOTE: u32 = 72;
const SITE_RECT: u32 = 76;
const SITE_NEAR: u32 = 84;
const SITE_FAR: u32 = 88;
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
const SITE_PACKED: u32 = 20;
/// The leader body's step beacon, for the stall dump only (`SKAM_STAGES`): a
/// spare word between `ret` and `one` that no protocol touches.
const SITE_STAGE: u32 = 12;
const SITE_GOT: u32 = 24;
const SITE_DONE: u32 = 28;
const SITE_TRIP: u32 = 92;

fn store_at(ops: &mut Vec<MirOp>, base: u8, at: u32, value: u8) {
    ops.push(MirOp::Sw {
        value,
        base,
        at: at as i32,
    });
}

fn load_at(ops: &mut Vec<MirOp>, dest: u8, base: u8, at: u32) {
    ops.push(MirOp::Lw {
        reg: dest,
        base,
        at: at as i32,
    });
}

/// The packed NoC coordinate of the logical `(x, y)` a site's scratch names,
/// read out of the staged table: `table[(y << 4) | x]`. The table is indexed by
/// shift rather than by multiply because its stride is the sixteen columns a
/// Blackhole can address.
fn packed_corner(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    sbase: u8,
    x_at: u32,
    y_at: u32,
) -> Result<u8, ttStatus> {
    let coords = pool.take()?;
    ops.push(MirOp::LoadArg {
        reg: coords,
        arg: crate::mover::ARG_COORDS,
    });
    let x = pool.take()?;
    let y = pool.take()?;
    let t = pool.take()?;
    load_at(ops, x, sbase, x_at);
    load_at(ops, y, sbase, y_at);
    ops.push(MirOp::Li { reg: t, value: 4 });
    ops.push(MirOp::IArith {
        op: IOp::Sll,
        d: y,
        a: y,
        b: t,
    });
    ops.push(MirOp::IArith {
        op: IOp::Or,
        d: x,
        a: x,
        b: y,
    });
    ops.push(MirOp::Li { reg: t, value: 2 });
    ops.push(MirOp::IArith {
        op: IOp::Sll,
        d: x,
        a: x,
        b: t,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: x,
        a: x,
        b: coords,
    });
    ops.push(MirOp::Lw {
        reg: t,
        base: x,
        at: 0,
    });
    pool.give(y);
    pool.give(x);
    pool.give(coords);
    Ok(t)
}

/// `dest = sbase + at`, for a small constant.
fn site_addr(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    dest: u8,
    sbase: u8,
    at: u32,
) -> Result<(), ttStatus> {
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: dest,
        a: sbase,
        b: reg::ZERO,
    });
    let c = pool.take()?;
    ops.push(MirOp::Li { reg: c, value: at });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: dest,
        a: dest,
        b: c,
    });
    pool.give(c);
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
fn pair_expand_pushes(
    k: &Kernel,
    cb_of: &BTreeMap<OpId, Cb>,
    site_of: &BTreeMap<OpId, usize>,
) -> BTreeMap<OpId, Vec<usize>> {
    let mut pushes: BTreeMap<Cb, Vec<OpId>> = BTreeMap::new();
    let mut expands: BTreeMap<Cb, Vec<(OpId, usize)>> = BTreeMap::new();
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
fn site_base(ops: &mut Vec<MirOp>, pool: &mut Pool, site: usize) -> Result<u8, ttStatus> {
    let base = pool.take()?;
    ops.push(MirOp::LoadArg {
        reg: base,
        arg: crate::mover::ARG_MCAST_SITES,
    });
    let off = pool.take()?;
    ops.push(MirOp::Li {
        reg: off,
        value: site as u32 * crate::mir::McastSite::BYTES,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: base,
        a: base,
        b: off,
    });
    pool.give(off);
    Ok(base)
}

/// The unpacker's wait for one expand trip's wake-up word.
///
/// The wait belongs at the arrival's own rate, the `expand`'s loop nest, not
/// at the consumer's: one `matmul` statement inside tt-metal's subblock nest
/// is four reads of one arrival, and the producer posts GOT once per expand
/// trip. When the consumer sits below the expand's nest, the wait is placed
/// at the head of the first loop the consumer adds (`loop_at[nest]`), so it
/// runs once per expand trip; at the same nest it is emitted in place.
fn arrival_wait(
    m: &mut MachineKernel,
    site: usize,
    nest: usize,
    loop_at: &mut [usize],
) -> Result<(), ttStatus> {
    let mut ops: Vec<MirOp> = Vec::new();
    let mut scratch = Pool::new(&PAGE_POOL);
    // B writes the word on every path (leader, receiver, outside), so the
    // unpack role's wait is unconditional and pairs with exactly one write
    // per trip.
    let sbase = site_base(&mut ops, &mut scratch, site)?;
    let got = scratch.take()?;
    site_addr(&mut ops, &mut scratch, got, sbase, SITE_GOT)?;
    // The wake-up is a counter, not a boolean: the producer increments GOT once
    // per trip on every path, and the consumer has consumed DONE arrivals, so
    // the trip it is about to read is GOT == DONE + 1. No word is cleared, so a
    // producer that runs ahead of the consumer cannot overwrite a wake-up the
    // consumer has not seen -- the boolean form did, and that is what made the
    // leader's own-done wait load-bearing (NOTES, `da04159d4`).
    let done = scratch.take()?;
    site_addr(&mut ops, &mut scratch, done, sbase, SITE_DONE)?;
    let bound = scratch.take()?;
    let word = scratch.take()?;
    ops.push(MirOp::Lw {
        reg: bound,
        base: done,
        at: 0,
    });
    let one = scratch.take()?;
    ops.push(MirOp::Li { reg: one, value: 1 });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: bound,
        a: bound,
        b: one,
    });
    scratch.give(one);
    scratch.give(done);
    ops.push(MirOp::L1PollBelow {
        base: got,
        reg: word,
        bound,
    });
    scratch.give(word);
    scratch.give(bound);
    scratch.give(got);
    scratch.give(sbase);
    if nest < loop_at.len() {
        // The first loop below the expand's nest: insert before its head so
        // every trip of the expand waits once, then every subblock reads.
        let at = loop_at[nest];
        let added = ops.len();
        m.ops
            .splice(at..at, ops.into_iter().map(|op| (Core::Unpack, op)));
        for slot in loop_at.iter_mut() {
            if *slot >= at {
                *slot += added;
            }
        }
    } else {
        for op in ops {
            m.push(Core::Unpack, op);
        }
    }
    Ok(())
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
fn mcast_drain(ops: &mut Vec<MirOp>, pool: &mut Pool) -> Result<(), ttStatus> {
    let untagged =
        tt_isa::arch::blackhole::noc::niu::TxnId::new(0).expect("transaction id 0 exists");
    niu_wait_zero(
        ops,
        pool,
        reg::T5,
        tt_isa::arch::blackhole::noc::niu::write_reqs_outgoing(untagged) as i32,
    )?;
    Ok(())
}

/// Write a step number into the site's spare stage word, so a timed-out launch
/// can say which step of the expand each core reached. `SKAM_STAGES` only.
fn stage_mark(ops: &mut Vec<MirOp>, pool: &mut Pool, sbase: u8, step: u32) -> Result<(), ttStatus> {
    if std::env::var_os("SKAM_STAGES").is_none() {
        return Ok(());
    }
    let word = pool.take()?;
    ops.push(MirOp::Li {
        reg: word,
        value: step,
    });
    store_at(ops, sbase, SITE_STAGE, word);
    pool.give(word);
    Ok(())
}

/// `*addr += 1`, where `addr` is a site-block word address in a register: the
/// trip-counted signal one core raises and another waits for with
/// `L1PollBelow`. One writer per word, so the read-modify-write is exact.
fn incr_word(ops: &mut Vec<MirOp>, pool: &mut Pool, addr: u8) -> Result<(), ttStatus> {
    let v = pool.take()?;
    ops.push(MirOp::Lw {
        reg: v,
        base: addr,
        at: 0,
    });
    let one = pool.take()?;
    ops.push(MirOp::Li { reg: one, value: 1 });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: v,
        a: v,
        b: one,
    });
    ops.push(MirOp::Sw {
        value: v,
        base: addr,
        at: 0,
    });
    pool.give(one);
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
fn within(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    sbase: u8,
    v_at: u32,
    lo_at: u32,
    hi_at: u32,
) -> Result<u8, ttStatus> {
    let value = pool.take()?;
    let span = pool.take()?;
    let out = pool.take()?;
    load_at(ops, value, sbase, v_at);
    load_at(ops, out, sbase, lo_at);
    // The lower bound first, while `value` still holds `v`: `!(v < lo)`.
    // `Eq` against the zero register inverts without needing a constant in a
    // register of its own.
    let below = pool.take()?;
    ops.push(MirOp::IArith {
        op: IOp::Slt,
        d: below,
        a: value,
        b: out,
    });
    let lower = pool.take()?;
    ops.push(MirOp::IArith {
        op: IOp::Eq,
        d: lower,
        a: below,
        b: reg::ZERO,
    });
    pool.give(below);
    ops.push(MirOp::IArith {
        op: IOp::Sub,
        d: value,
        a: value,
        b: out,
    });
    load_at(ops, span, sbase, hi_at);
    load_at(ops, out, sbase, lo_at);
    ops.push(MirOp::IArith {
        op: IOp::Sub,
        d: span,
        a: span,
        b: out,
    });
    ops.push(MirOp::IArith {
        op: IOp::Slt,
        d: out,
        a: span,
        b: value,
    });
    let inside = pool.take()?;
    // `!(span < value)`: `Eq` against the zero register inverts without needing
    // a constant in a register of its own.
    ops.push(MirOp::IArith {
        op: IOp::Eq,
        d: inside,
        a: out,
        b: reg::ZERO,
    });
    // Both bounds: a core below `lo` or above `hi` is outside.
    ops.push(MirOp::IArith {
        op: IOp::And,
        d: inside,
        a: inside,
        b: lower,
    });
    pool.give(lower);
    pool.give(out);
    pool.give(span);
    pool.give(value);
    Ok(inside)
}

/// The first and last coordinate an extent names, into the site's scratch:
/// `Whole` is the launch grid's own extent, `At` is one coordinate, `Range` is
/// `a .. b - 1`.
#[allow(clippy::too_many_arguments)]
fn extent_bounds(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
    ops: &mut Vec<MirOp>,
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
            ops.push(MirOp::LoadArg {
                reg: n,
                arg: whole_arg,
            });
            let one = pool.take()?;
            ops.push(MirOp::Li { reg: one, value: 1 });
            ops.push(MirOp::IArith {
                op: IOp::Sub,
                d: n,
                a: n,
                b: one,
            });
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
            ops.push(MirOp::Li { reg: one, value: 1 });
            ops.push(MirOp::IArith {
                op: IOp::Sub,
                d: r,
                a: r,
                b: one,
            });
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
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn expand_to(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    m: &mut MachineKernel,
    site: usize,
    src: OpId,
    offset: OpId,
    pages: OpId,
    span: Span,
    from: Span,
    pending: &mut Vec<(Cb, usize, Vec<crate::ir::OpId>)>,
    pull: bool,
    packer_fill: bool,
) -> Result<(), ttStatus> {
    use crate::mover::{ARG_COORDS, ARG_GRID_X, ARG_GRID_Y, ARG_MCAST_SITES};
    let cb = *plan
        .cb
        .get(&src)
        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let (dtype, page) = match *k.at(src) {
        Op::Cb { dtype, page, .. } => (dtype, page),
        _ => {
            eprintln!(
                "libskamandros: {}: expand of {src}: {:?} is not a cb",
                ttStatus::TT_ERROR_NOT_A_BUFFER,
                k.at(src)
            );
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    let page_bytes = crate::ir::page_bytes(dtype, page);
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

    let mut ops: Vec<MirOp> = Vec::new();
    let mut pool = Pool::new(&MOVER_POOL);

    // The site block. `sbase` stays live for the whole op; everything else is
    // reloaded from scratch when it is needed, because six registers is the
    // whole pool.
    let sbase = pool.take()?;
    ops.push(MirOp::LoadArg {
        reg: sbase,
        arg: ARG_MCAST_SITES,
    });
    {
        let off = pool.take()?;
        ops.push(MirOp::Li {
            reg: off,
            value: site as u32 * crate::mir::McastSite::BYTES,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: sbase,
            a: sbase,
            b: off,
        });
        pool.give(off);
    }

    // This core's coordinate, and the span's bounds.
    {
        let x = pool.take()?;
        ops.push(MirOp::LoadCoord { reg: x, axis: 0 });
        store_at(&mut ops, sbase, SITE_MY_X, x);
        pool.give(x);
        let y = pool.take()?;
        ops.push(MirOp::LoadCoord { reg: y, axis: 1 });
        store_at(&mut ops, sbase, SITE_MY_Y, y);
        pool.give(y);
    }
    extent_bounds(
        k, plan, param, loops, &m.cbs, &mut ops, &mut pool, sbase, span.x, SITE_LO_X, SITE_HI_X,
        ARG_GRID_X,
    )?;
    extent_bounds(
        k, plan, param, loops, &m.cbs, &mut ops, &mut pool, sbase, span.y, SITE_LO_Y, SITE_HI_Y,
        ARG_GRID_Y,
    )?;

    // inside := the span holds me on both axes.
    let inside = within(&mut ops, &mut pool, sbase, SITE_MY_X, SITE_LO_X, SITE_HI_X)?;
    {
        let other = within(&mut ops, &mut pool, sbase, SITE_MY_Y, SITE_LO_Y, SITE_HI_Y)?;
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: inside,
            a: inside,
            b: other,
        });
        pool.give(other);
    }

    // leader := inside, and my coordinate agrees with the pick on every axis it
    // pins. The pick's coordinate on a pinned axis is also the leader a
    // receiver credits, so it is kept.
    let leader = pool.take()?;
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: leader,
        a: inside,
        b: reg::ZERO,
    });
    for (extent, my_at, lead_at) in [
        (from.x, SITE_MY_X, SITE_LEAD_X),
        (from.y, SITE_MY_Y, SITE_LEAD_Y),
    ] {
        match extent {
            Extent::Whole => {
                let mine = pool.take()?;
                load_at(&mut ops, mine, sbase, my_at);
                store_at(&mut ops, sbase, lead_at, mine);
                pool.give(mine);
            }
            Extent::At(v) => {
                let picked = pool.take()?;
                scalar_with(
                    k,
                    &mut ops,
                    param,
                    loops,
                    v,
                    picked,
                    &mut pool,
                    &MOVER_INDEX,
                    plan,
                    &m.cbs,
                )?;
                store_at(&mut ops, sbase, lead_at, picked);
                let mine = pool.take()?;
                load_at(&mut ops, mine, sbase, my_at);
                let same = pool.take()?;
                ops.push(MirOp::IArith {
                    op: IOp::Eq,
                    d: same,
                    a: mine,
                    b: picked,
                });
                ops.push(MirOp::IArith {
                    op: IOp::And,
                    d: leader,
                    a: leader,
                    b: same,
                });
                pool.give(same);
                pool.give(mine);
                pool.give(picked);
            }
            Extent::Range(..) => {
                return Err(crate::status::internal_bug(
                    "lower: an expand pick axis is a run",
                ));
            }
        }
    }
    store_at(&mut ops, sbase, SITE_IS_LEADER, leader);
    // receiver := inside && !leader
    {
        let receiver = pool.take()?;
        ops.push(MirOp::IArith {
            op: IOp::Eq,
            d: receiver,
            a: leader,
            b: reg::ZERO,
        });
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: receiver,
            a: receiver,
            b: inside,
        });
        store_at(&mut ops, sbase, SITE_IS_RECEIVER, receiver);
        pool.give(receiver);
    }
    pool.give(leader);
    pool.give(inside);

    // --- the leader's body
    let cond = pool.take()?;
    load_at(&mut ops, cond, sbase, SITE_IS_LEADER);
    ops.push(MirOp::IfNonZero { cond });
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

    // Its rectangle: the span's whole extent on an axis the pick pins to one
    // cell (a scalar pick is one value for the whole group), and its own
    // coordinate on an axis the pick leaves open (`..` — "the coordinate this
    // receiver already has", so the slab is one cell thick).
    for (extent, my_at, lo_at, hi_at) in [
        (from.x, SITE_MY_X, SITE_LO_X, SITE_HI_X),
        (from.y, SITE_MY_Y, SITE_LO_Y, SITE_HI_Y),
    ] {
        if matches!(extent, Extent::Whole) {
            let mine = pool.take()?;
            load_at(&mut ops, mine, sbase, my_at);
            store_at(&mut ops, sbase, lo_at, mine);
            store_at(&mut ops, sbase, hi_at, mine);
            pool.give(mine);
        }
    }
    // remote := the rectangle's cells less this one. Zero means the span pins
    // this core alone, so there is no request to make.
    {
        let cells = pool.take()?;
        let other = pool.take()?;
        load_at(&mut ops, cells, sbase, SITE_HI_X);
        load_at(&mut ops, other, sbase, SITE_LO_X);
        ops.push(MirOp::IArith {
            op: IOp::Sub,
            d: cells,
            a: cells,
            b: other,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: cells,
            a: cells,
            b: reg::ZERO,
        });
        let one = pool.take()?;
        ops.push(MirOp::Li { reg: one, value: 1 });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: cells,
            a: cells,
            b: one,
        });
        load_at(&mut ops, other, sbase, SITE_HI_Y);
        let height = pool.take()?;
        load_at(&mut ops, height, sbase, SITE_LO_Y);
        ops.push(MirOp::IArith {
            op: IOp::Sub,
            d: other,
            a: other,
            b: height,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: other,
            a: other,
            b: one,
        });
        ops.push(MirOp::IArith {
            op: IOp::Mul,
            d: cells,
            a: cells,
            b: other,
        });
        ops.push(MirOp::IArith {
            op: IOp::Sub,
            d: cells,
            a: cells,
            b: one,
        });
        store_at(&mut ops, sbase, SITE_REMOTE, cells);
        stage_mark(&mut ops, &mut pool, sbase, 3)?;
        pool.give(one);
        pool.give(height);
        pool.give(other);
        pool.give(cells);
    }
    {
        let remote = pool.take()?;
        load_at(&mut ops, remote, sbase, SITE_REMOTE);
        ops.push(MirOp::IfNonZero { cond: remote });
        pool.give(remote);
    }

    // One credit per receiver, taken as a batch: the counter only grows, so the
    // leader's subtraction leaves the difference for the next page.
    {
        let credit = pool.take()?;
        site_addr(&mut ops, &mut pool, credit, sbase, SITE_CREDIT)?;
        let remote = pool.take()?;
        load_at(&mut ops, remote, sbase, SITE_REMOTE);
        let value = pool.take()?;
        ops.push(MirOp::L1PollBelow {
            base: credit,
            reg: value,
            bound: remote,
        });
        ops.push(MirOp::IArith {
            op: IOp::Sub,
            d: value,
            a: value,
            b: remote,
        });
        pool.give(remote);
        ops.push(MirOp::Sw {
            value,
            base: credit,
            at: 0,
        });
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
        ops.push(MirOp::Li { reg: one, value: 1 });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: bound,
            a: trip,
            b: one,
        });
        pool.give(one);
        pool.give(trip);
        let packed = pool.take()?;
        site_addr(&mut ops, &mut pool, packed, sbase, SITE_PACKED)?;
        let cur = pool.take()?;
        ops.push(MirOp::L1PollBelow {
            base: packed,
            reg: cur,
            bound,
        });
        pool.give(cur);
        pool.give(packed);
        pool.give(bound);
    }

    // The rectangle's word: the far corner in the low half and the near corner
    // in the high half, both in the NoC's own coordinates. The corners come from
    // the staged table, because a logical column is not a physical one on a
    // harvested chip.
    {
        let far = packed_corner(&mut ops, &mut pool, sbase, SITE_HI_X, SITE_HI_Y)?;
        store_at(&mut ops, sbase, SITE_FAR, far);
        pool.give(far);
        let near = packed_corner(&mut ops, &mut pool, sbase, SITE_LO_X, SITE_LO_Y)?;
        store_at(&mut ops, sbase, SITE_NEAR, near);
        pool.give(near);

        // rect = x_end | y_end << 6 | x_start << 12 | y_start << 18
        let rect = pool.take()?;
        let far = pool.take()?;
        let mask = pool.take()?;
        load_at(&mut ops, far, sbase, SITE_FAR);
        ops.push(MirOp::Li {
            reg: mask,
            value: 0x3F,
        });
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: rect,
            a: far,
            b: mask,
        });
        ops.push(MirOp::Li {
            reg: mask,
            value: 0xFC0,
        });
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: far,
            a: far,
            b: mask,
        });
        ops.push(MirOp::IArith {
            op: IOp::Or,
            d: rect,
            a: rect,
            b: far,
        });
        pool.give(far);
        let near = pool.take()?;
        load_at(&mut ops, near, sbase, SITE_NEAR);
        ops.push(MirOp::Li {
            reg: mask,
            value: 0x3F,
        });
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: near,
            a: near,
            b: mask,
        });
        ops.push(MirOp::Li {
            reg: mask,
            value: 12,
        });
        ops.push(MirOp::IArith {
            op: IOp::Sll,
            d: near,
            a: near,
            b: mask,
        });
        ops.push(MirOp::IArith {
            op: IOp::Or,
            d: rect,
            a: rect,
            b: near,
        });
        load_at(&mut ops, near, sbase, SITE_NEAR);
        ops.push(MirOp::Li {
            reg: mask,
            value: 6,
        });
        ops.push(MirOp::IArith {
            op: IOp::Srl,
            d: near,
            a: near,
            b: mask,
        });
        ops.push(MirOp::Li {
            reg: mask,
            value: 0x3F,
        });
        ops.push(MirOp::IArith {
            op: IOp::And,
            d: near,
            a: near,
            b: mask,
        });
        // `y_start` sits 24 bits above `x_start`: six node-id bits each, and the
        // coordinate word is `x_end | y_end << 6 | x_start << 12 | y_start << 18`
        // (tt-metal's `NOC_MULTICAST_COORD`).
        ops.push(MirOp::Li {
            reg: mask,
            value: 18,
        });
        ops.push(MirOp::IArith {
            op: IOp::Sll,
            d: near,
            a: near,
            b: mask,
        });
        ops.push(MirOp::IArith {
            op: IOp::Or,
            d: rect,
            a: rect,
            b: near,
        });
        store_at(&mut ops, sbase, SITE_RECT, rect);
        pool.give(mask);
        pool.give(near);
        pool.give(rect);
    }

    // The block: the cb's page `offset`, `pages` of them, and every receiver's
    // landing page is the same index — the program is uniform, so both sides
    // name it the same way. A block reserves its pages in one go, so they are
    // contiguous from that page, and the program says how many by `pages`
    // (tt-metal's `in0_block_size_bytes`, one `send` for the whole block).
    let count = k
        .const_i32(pages)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or(ttStatus::TT_TODO_COLLECTIVE)?;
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
        let page_addr = expand_block_addr(
            k, plan, param, loops, &mut ops, &mut pool, cb, offset, page_bytes, &m.cbs,
        )?;
        for chunk in 0..chunks {
            if chunk > 0 {
                let step = per
                    .checked_mul(page_bytes)
                    .ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
                // `Li` into a scratch and add: the mover pool is six registers, and
                // the address is the only long-lived one here.
                let at_reg = pool.take()?;
                ops.push(MirOp::Li {
                    reg: at_reg,
                    value: step,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: page_addr,
                    a: page_addr,
                    b: at_reg,
                });
                pool.give(at_reg);
            }
            let len = (count - chunk * per).min(per) * page_bytes;
            emit_mcast_request(&mut ops, &mut pool, sbase, page_addr, page_addr, len, true)?;
        }
        pool.give(page_addr);
        stage_mark(&mut ops, &mut pool, sbase, 5)?;
    }
    // The arrival flag: four bytes from this site's `one` to the same word in
    // every receiver.
    {
        let one = pool.take()?;
        site_addr(&mut ops, &mut pool, one, sbase, SITE_ONE)?;
        let arrive = pool.take()?;
        site_addr(&mut ops, &mut pool, arrive, sbase, SITE_ARRIVE)?;
        emit_mcast_request(&mut ops, &mut pool, sbase, one, arrive, 4, false)?;
        stage_mark(&mut ops, &mut pool, sbase, 6)?;
        pool.give(arrive);
        pool.give(one);
    }
    // The barrier's placement is tt-metal's, not a choice of ours: payload and
    // then flag are both dispatched, and only after them does the sender fence
    // (`mcast_pipe.inl`: `send_rectangle_` calls `send_data_` then
    // `signal_ready_`, lines 145-146; `send` calls `fence_`, line 99). Nothing
    // sits between the payload and its flag — the flag is the unlinked
    // terminator of the payload's linked sequence (`mcast_pipe.inl:240-248`),
    // and that link is what orders the two. The drain is the source-read fence
    // (`pipe_common.hpp::wait_write_sources_read`): every untagged write has
    // left the NIU. `SKAM_NO_MCAST_FENCE` is the test-only control that drops
    // it, so one binary can run the same program with and without it.
    if std::env::var_os("SKAM_NO_MCAST_FENCE").is_none() {
        mcast_drain(&mut ops, &mut pool)?;
    }
    stage_mark(&mut ops, &mut pool, sbase, 7)?;
    // The requests' completion is the receivers' credits, not an
    // acknowledgement: a credit can only be deposited after the page was
    // consumed, which is after the NIU drained it out of this core's L1. So
    // nothing waits on this transaction id's counter, and nothing reads it —
    // which is also why it is a second id, so its drift cannot disturb the
    // copies' wait for their own.
    ops.push(MirOp::EndIf);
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
        site_addr(&mut ops, &mut pool, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
        let trip_at = pool.take()?;
        site_addr(&mut ops, &mut pool, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
    }
    ops.push(MirOp::EndIf);

    // --- the receiver's body: give the leader its credit, then wait — with the
    // L0 cache invalidated — for the flag the leader's second multicast writes.
    let cond = pool.take()?;
    load_at(&mut ops, cond, sbase, SITE_IS_RECEIVER);
    ops.push(MirOp::IfNonZero { cond });
    pool.give(cond);
    // The unpacker's consume signal: T0 counts every unpacked arrival into
    // DONE, and this trip's deposit waits for the previous trip's count, so
    // the leader's next send never overwrites a page T0 is still reading.
    {
        // `SKAM_LAG` is how many blocks the credit lets the leader run ahead
        // (the operand ring's depth minus one; `SKAM_DEPTH` sets the ring).
        let lag: u32 = std::env::var("SKAM_LAG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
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
        ops.push(MirOp::IfNonZero { cond: trip });
        let bound = pool.take()?;
        let one = pool.take()?;
        ops.push(MirOp::Li { reg: one, value: lag });
        ops.push(MirOp::IArith {
            op: IOp::Sub,
            d: bound,
            a: trip,
            b: one,
        });
        // `trip - lag` underflows for the first `lag` trips; clamp to 0.
        let lt = pool.take()?;
        ops.push(MirOp::IArith {
            op: IOp::Slt,
            d: lt,
            a: trip,
            b: one,
        });
        ops.push(MirOp::IfNonZero { cond: lt });
        ops.push(MirOp::Li { reg: bound, value: 0 });
        ops.push(MirOp::EndIf);
        pool.give(lt);
        pool.give(one);
        let done = pool.take()?;
        site_addr(&mut ops, &mut pool, done, sbase, SITE_DONE)?;
        let cur = pool.take()?;
        ops.push(MirOp::L1PollBelow {
            base: done,
            reg: cur,
            bound,
        });
        pool.give(cur);
        pool.give(done);
        pool.give(bound);
        ops.push(MirOp::EndIf);
        pool.give(trip);
    }
    // The leader's endpoint, held live past the credit deposit: a pull
    // reads the page through it after the arrival flag lands.
    let lead = pool.take()?;
    {
        // The leader's packed coordinate, from the coordinate table.
        let coords = pool.take()?;
        ops.push(MirOp::LoadArg {
            reg: coords,
            arg: ARG_COORDS,
        });
        let a = pool.take()?;
        let b = pool.take()?;
        let c = pool.take()?;
        load_at(&mut ops, a, sbase, SITE_LEAD_X);
        load_at(&mut ops, b, sbase, SITE_LEAD_Y);
        ops.push(MirOp::Li { reg: c, value: 4 });
        ops.push(MirOp::IArith {
            op: IOp::Sll,
            d: b,
            a: b,
            b: c,
        });
        ops.push(MirOp::IArith {
            op: IOp::Or,
            d: a,
            a: a,
            b,
        });
        ops.push(MirOp::Li { reg: c, value: 2 });
        ops.push(MirOp::IArith {
            op: IOp::Sll,
            d: a,
            a: a,
            b: c,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: a,
            a: a,
            b: coords,
        });
        ops.push(MirOp::Lw {
            reg: b,
            base: a,
            at: 0,
        });
        pool.give(c);
        pool.give(coords);
        // The credit word lives in the leader's tile.
        let credit = pool.take()?;
        site_addr(&mut ops, &mut pool, credit, sbase, SITE_CREDIT)?;
        let ret = pool.take()?;
        site_addr(&mut ops, &mut pool, ret, sbase, SITE_RET)?;
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: lead,
            a: b,
            b: reg::ZERO,
        });
        pool.give(b);
        pool.give(a);
        emit_atomic_increment(
            &mut ops,
            &mut pool,
            credit,
            lead,
            ret,
            (SITE_CREDIT >> 2) & 3,
        )?;
        // `lead` stays live: a pull reads the page through it below.
        pool.give(ret);
        pool.give(credit);
    }
    {
        let arrive = pool.take()?;
        site_addr(&mut ops, &mut pool, arrive, sbase, SITE_ARRIVE)?;
        let word = pool.take()?;
        ops.push(MirOp::L1PollNonZero {
            base: arrive,
            reg: word,
        });
        ops.push(MirOp::Sw {
            value: reg::ZERO,
            base: arrive,
            at: 0,
        });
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
        let page_addr = expand_block_addr(
            k, plan, param, loops, &mut ops, &mut pool, cb, offset, page_bytes, &m.cbs,
        )?;
        for chunk in 0..chunks {
            if chunk > 0 {
                let step = per
                    .checked_mul(page_bytes)
                    .ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
                let at_reg = pool.take()?;
                ops.push(MirOp::Li {
                    reg: at_reg,
                    value: step,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: page_addr,
                    a: page_addr,
                    b: at_reg,
                });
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
        site_addr(&mut ops, &mut pool, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
    }
    // This trip's receive ran: count it, the bound the next trip's waits name.
    {
        let trip_at = pool.take()?;
        site_addr(&mut ops, &mut pool, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
    }
    ops.push(MirOp::EndIf);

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
        ops.push(MirOp::IArith {
            op: IOp::Or,
            d: either,
            a: leader,
            b: receiver,
        });
        pool.give(leader);
        pool.give(receiver);
        let outside = pool.take()?;
        ops.push(MirOp::IArith {
            op: IOp::Eq,
            d: outside,
            a: either,
            b: reg::ZERO,
        });
        pool.give(either);
        ops.push(MirOp::IfNonZero { cond: outside });
        pool.give(outside);
        let got = pool.take()?;
        site_addr(&mut ops, &mut pool, got, sbase, SITE_GOT)?;
        incr_word(&mut ops, &mut pool, got)?;
        pool.give(got);
        let trip_at = pool.take()?;
        site_addr(&mut ops, &mut pool, trip_at, sbase, SITE_TRIP)?;
        incr_word(&mut ops, &mut pool, trip_at)?;
        pool.give(trip_at);
        ops.push(MirOp::EndIf);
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
const CMD_BUF_READ: u32 = 1;
const CMD_BUF_AT: u32 = 3;

/// A command buffer's offset from the NIU base.
fn cmd_buf_bias(buffer: u32) -> i32 {
    (buffer * tt_isa::arch::blackhole::noc::niu::initiator::STRIDE as u32) as i32
}

/// `reg += delta` with the hardware's 12-bit `addi`, in as many instructions as
/// the constant needs (a bias of `0x800` is two `addi 1024`). The split is why
/// a command buffer costs no register: the alternative, an `li` of the offset
/// and an `add`, would hold one across the whole request and a narrow copy has
/// none to give.
fn add_imm(ops: &mut Vec<MirOp>, reg: u8, delta: i32) {
    let step = if delta < 0 { -1024 } else { 1024 };
    let mut left = delta;
    while left != 0 {
        let now = if left.abs() > 1024 { step } else { left };
        ops.push(MirOp::Addi {
            d: reg,
            s: reg,
            imm: now,
        });
        left -= now;
    }
}

/// Spin until the word at `at(base)` reads zero: `lw`, then `bne` back to it.
/// These are the hardware's own two instructions, so the same spin serves a
/// request's `CMD_CTRL` on any command buffer and a status counter on `t5`.
/// The `lw` of `CMD_CTRL` first is the ordering `Counters.md:42-43` asks for
/// between an issue and the counters it feeds; `SKAM_NO_FENCE` is the
/// test-only control that omits it.
fn niu_wait_zero(ops: &mut Vec<MirOp>, pool: &mut Pool, base: u8, at: i32) -> Result<(), ttStatus> {
    let word = pool.take()?;
    if std::env::var_os("SKAM_NO_FENCE").is_none() {
        ops.push(MirOp::Lw {
            reg: word,
            base,
            at: tt_isa::arch::blackhole::noc::niu::initiator::CMD_CTRL as i32,
        });
    }
    ops.push(MirOp::Lw {
        reg: word,
        base,
        at,
    });
    ops.push(MirOp::Bne {
        a: word,
        b: reg::ZERO,
        imm: -4,
    });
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
fn emit_mcast_request(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    sbase: u8,
    src: u8,
    dest: u8,
    len: u32,
    linked: bool,
) -> Result<(), ttStatus> {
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
    let ctrl: u32 =
        2 | (1 << 4) | (1 << 5) | if linked { 1 << 6 } else { 0 } | (1 << 7) | (1 << 8) | (1 << 15);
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
        ops.push(MirOp::Sw {
            value,
            base: reg::T5,
            at: at as i32,
        });
    }
    // Untagged, as tt-metal's multicast is: `noc.h`'s `async_write_multicast`
    // static_asserts "Mcasts with transaction id are not supported yet", and
    // its source-reuse fence waits the untagged writes' outgoing queue. The
    // field is written explicitly so a copy's tag on this initiator cannot be
    // inherited.
    let word = pool.take()?;
    ops.push(MirOp::Li {
        reg: word,
        value: 0,
    });
    ops.push(MirOp::Sw {
        value: word,
        base: reg::T5,
        at: initiator::PACKET_TAG as i32,
    });
    for (value, at) in [
        (ctrl, initiator::CTRL),
        (len, initiator::AT_LEN_BE),
        (0, initiator::AT_DATA),
        (1, initiator::CMD_CTRL),
    ] {
        ops.push(MirOp::Li { reg: word, value });
        ops.push(MirOp::Sw {
            value: word,
            base: reg::T5,
            at: at as i32,
        });
    }
    // Accepted, not completed: the initiator is free for the next request.
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    pool.give(word);
    pool.give(rect);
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
fn emit_pull_request(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    targ: u8,
    targ_hi: u8,
    ret: u8,
    len: u32,
) -> Result<(), ttStatus> {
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
        ops.push(MirOp::Sw {
            value,
            base: reg::T5,
            at: at as i32,
        });
    }
    ops.push(MirOp::Increment { reg: reg::S5 });
    let word = pool.take()?;
    for (value, at) in [
        (
            (crate::mover::TXN.index() as u32) << 10,
            initiator::PACKET_TAG,
        ),
        (CMD_RD | RESP_MARKED | STATIC_VC_1, initiator::CTRL),
        (len, initiator::AT_LEN_BE),
    ] {
        ops.push(MirOp::Li { reg: word, value });
        ops.push(MirOp::Sw {
            value: word,
            base: reg::T5,
            at: at as i32,
        });
    }
    ops.push(MirOp::Sw {
        value: reg::ZERO,
        base: reg::T5,
        at: initiator::AT_DATA as i32,
    });
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    ops.push(MirOp::Li {
        reg: word,
        value: 1,
    });
    ops.push(MirOp::Sw {
        value: word,
        base: reg::T5,
        at: initiator::CMD_CTRL as i32,
    });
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
fn emit_atomic_increment(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    target: u8,
    target_hi: u8,
    ret: u8,
    ofs: u32,
) -> Result<(), ttStatus> {
    use tt_isa::arch::blackhole::noc::niu::{RESP_MARKED, STATIC_VC_1, initiator};
    let bias = cmd_buf_bias(CMD_BUF_AT);
    add_imm(ops, reg::T5, bias);
    const CMD_AT: u32 = 1;
    const AT_INCREMENT: u32 = 1 << 12;
    let word = pool.take()?;
    for (at, value) in [
        (initiator::TARG_ADDR_LO, target),
        (initiator::TARG_ADDR_MID, reg::ZERO),
        (initiator::TARG_ADDR_HI, target_hi),
        (initiator::RET_ADDR_LO, ret),
        (initiator::RET_ADDR_MID, reg::ZERO),
        (initiator::RET_ADDR_HI, reg::T3),
    ] {
        ops.push(MirOp::Sw {
            value,
            base: reg::T5,
            at: at as i32,
        });
    }
    let len_be = AT_INCREMENT | (31 << 2) | ofs;
    for (value, at) in [
        (
            (crate::mover::TXN.index() as u32) << 10,
            initiator::PACKET_TAG,
        ),
        (CMD_AT | RESP_MARKED | STATIC_VC_1, initiator::CTRL),
        (len_be, initiator::AT_LEN_BE),
        (1, initiator::AT_DATA),
        (1, initiator::CMD_CTRL),
    ] {
        ops.push(MirOp::Li { reg: word, value });
        ops.push(MirOp::Sw {
            value: word,
            base: reg::T5,
            at: at as i32,
        });
    }
    niu_wait_zero(ops, pool, reg::T5, initiator::CMD_CTRL as i32)?;
    ops.push(MirOp::Lw {
        reg: word,
        base: reg::T5,
        at: initiator::CMD_CTRL as i32,
    });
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
struct RequestPlan {
    page: u8,
    units: u8,
}

impl RequestPlan {
    /// Resolve the plan for requests of `unit_bytes` against `block`: one
    /// `Lw` of the page size and one division, before any request.
    fn setup(ops: &mut Vec<MirOp>, block: i32, unit_bytes: u32) -> RequestPlan {
        let plan = RequestPlan {
            page: reg::S10,
            units: reg::S11,
        };
        ops.push(MirOp::Lw {
            reg: plan.page,
            base: reg::A0,
            at: block + crate::mover::interleaved_page(),
        });
        ops.push(MirOp::Li {
            reg: plan.units,
            value: unit_bytes,
        });
        ops.push(MirOp::IArith {
            op: IOp::Div,
            d: plan.units,
            a: plan.page,
            b: plan.units,
        });
        plan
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
#[allow(clippy::too_many_arguments)]
fn narrow_pair(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    inbound: bool,
    cb: Cb,
    block: i32,
    dtype: crate::ir::DType,
    page_unit: RegShape,
    page_bytes: u32,
    run: crate::ir::Dim,
    value: u8,
    lane: Option<u8>,
    cb_row: Option<u32>,
    target: Target,
    plan: Option<&RequestPlan>,
) -> Result<(), ttStatus> {
    let el = u32::from(dtype.bytes());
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
    let run_bytes = u32::from(run)
        .checked_mul(half)
        .ok_or(ttStatus::TT_ERROR_NOC_REQUEST_BYTES)?;
    /// `out = ((in % 32) / 16) * b + ((in % 32) % 16) * c` — the byte of row
    /// `in` inside its page: the tiled order's face and element placement. The
    /// page itself is `in / 32`, kept separate so the page index stays small
    /// (see [`interleaved_address`]).
    fn row_within(
        ops: &mut Vec<MirOp>,
        pool: &mut Pool,
        input: u8,
        out: u8,
        b: u32,
        c: u32,
    ) -> Result<(), ttStatus> {
        let thirty_two = pool.take()?;
        ops.push(MirOp::Li {
            reg: thirty_two,
            value: 32,
        });
        let row = pool.take()?;
        ops.push(MirOp::IArith {
            op: IOp::Rem,
            d: row,
            a: input,
            b: thirty_two,
        });
        let pair = pool.take()?;
        ops.push(MirOp::Li {
            reg: thirty_two,
            value: 16,
        });
        ops.push(MirOp::IArith {
            op: IOp::Div,
            d: pair,
            a: row,
            b: thirty_two,
        });
        ops.push(MirOp::Li {
            reg: thirty_two,
            value: b,
        });
        ops.push(MirOp::IArith {
            op: IOp::Mul,
            d: out,
            a: pair,
            b: thirty_two,
        });
        pool.give(pair);
        ops.push(MirOp::Li {
            reg: thirty_two,
            value: 16,
        });
        ops.push(MirOp::IArith {
            op: IOp::Rem,
            d: row,
            a: row,
            b: thirty_two,
        });
        ops.push(MirOp::Li {
            reg: thirty_two,
            value: c,
        });
        ops.push(MirOp::IArith {
            op: IOp::Mul,
            d: row,
            a: row,
            b: thirty_two,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: out,
            a: out,
            b: row,
        });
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
    ops.push(MirOp::Li {
        reg: thirty_two,
        value: 32,
    });
    ops.push(MirOp::IArith {
        op: IOp::Div,
        d: page_index,
        a: value,
        b: thirty_two,
    });
    pool.give(thirty_two);
    let within = pool.take()?;
    row_within(ops, pool, value, within, 2 * face, row_bytes)?;
    let second = pool.take()?;
    ops.push(MirOp::Li {
        reg: second,
        value: face,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: second,
        a: within,
        b: second,
    });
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
                ops.push(MirOp::Li {
                    reg: s,
                    value: page_bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: cb_reg,
                    a: counter,
                    b: s,
                });
                pool.give(s);
            } else {
                row_within(ops, pool, counter, cb_reg, 2 * face, row_bytes)?;
                let d = pool.take()?;
                let s = pool.take()?;
                ops.push(MirOp::Li {
                    reg: s,
                    value: rows_per_page,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Div,
                    d: d,
                    a: counter,
                    b: s,
                });
                ops.push(MirOp::Li {
                    reg: s,
                    value: page_bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Mul,
                    d: d,
                    a: d,
                    b: s,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: cb_reg,
                    a: cb_reg,
                    b: d,
                });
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
                (n / rows_per_page)
                    .saturating_mul(page_bytes)
                    .saturating_add(within)
            };
            ops.push(MirOp::Li {
                reg: cb_reg,
                value: byte,
            });
        }
    }
    emit_request(
        ops,
        pool,
        inbound,
        cb,
        block,
        run_bytes,
        page_index,
        Some(within),
        Some(cb_reg),
        target,
        None,
        None,
        plan,
    )?;
    // The second half: the next face on the parameter side, and the next face's
    // row (or the elements after the first sixteen) on the cb side.
    let step = pool.take()?;
    ops.push(MirOp::Li {
        reg: step,
        value: if page_unit == RegShape::Tile {
            face
        } else {
            half
        },
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: cb_reg,
        a: cb_reg,
        b: step,
    });
    pool.give(step);
    emit_request(
        ops,
        pool,
        inbound,
        cb,
        block,
        run_bytes,
        page_index,
        Some(second),
        Some(cb_reg),
        target,
        None,
        None,
        plan,
    )?;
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
fn interleaved_address(
    ops: &mut Vec<MirOp>,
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
            ops.push(MirOp::Lw {
                reg: page_bytes,
                base: reg::A0,
                at: block + crate::mover::interleaved_page(),
            });
            (page_bytes, false)
        }
    };
    // The channel count is one word of the launch head, shared by every
    // parameter, not a per-tensor block word.
    let banks = pool.take()?;
    ops.push(MirOp::Lw {
        reg: banks,
        base: reg::A0,
        at: crate::mover::ARG_BANKS,
    });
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
                    ops.push(MirOp::Li {
                        reg: units,
                        value: unit_bytes,
                    });
                    ops.push(MirOp::IArith {
                        op: IOp::Div,
                        d: units,
                        a: page_bytes,
                        b: units,
                    });
                    units
                }
            };
            let page_id = pool.take()?;
            ops.push(MirOp::IArith {
                op: IOp::Div,
                d: page_id,
                a: index,
                b: units,
            });
            let inside = pool.take()?;
            ops.push(MirOp::IArith {
                op: IOp::Mul,
                d: inside,
                a: page_id,
                b: units,
            });
            ops.push(MirOp::IArith {
                op: IOp::Sub,
                d: inside,
                a: index,
                b: inside,
            });
            ops.push(MirOp::Li {
                reg: units,
                value: unit_bytes,
            });
            ops.push(MirOp::IArith {
                op: IOp::Mul,
                d: inside,
                a: inside,
                b: units,
            });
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
    ops.push(MirOp::IArith {
        op: IOp::Rem,
        d: bank,
        a: page_id,
        b: banks,
    });
    ops.push(MirOp::IArith {
        op: IOp::Div,
        d: stripe,
        a: page_id,
        b: banks,
    });
    // `stripe` becomes the in-channel byte offset in place: `*= page_bytes`,
    // then `+= inside`. Reusing it is what keeps this vector one register
    // short of the mover pool's limit, which a request's command-buffer base
    // needs.
    ops.push(MirOp::IArith {
        op: IOp::Mul,
        d: stripe,
        a: stripe,
        b: page_bytes,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: stripe,
        a: stripe,
        b: inside,
    });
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
    ops.push(MirOp::Li {
        reg: four,
        value: 4,
    });
    ops.push(MirOp::IArith {
        op: IOp::Mul,
        d: bank,
        a: bank,
        b: four,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: bank,
        a: reg::A0,
        b: bank,
    });
    pool.give(four);
    let hi = pool.take()?;
    ops.push(MirOp::Lw {
        reg: hi,
        base: bank,
        at: 0,
    });
    let lo = pool.take()?;
    ops.push(MirOp::Lw {
        reg: lo,
        base: reg::A0,
        at: block,
    });
    ops.push(MirOp::IArith {
        op: IOp::Add,
        d: lo,
        a: lo,
        b: stripe,
    });
    pool.give(bank);
    pool.give(stripe);
    Ok((lo, hi))
}

/// Take a register holding the cb's page-zero address: `LIMIT - SIZE`, the
/// buffer's own base. The fifo pointer paces circular-buffer operations; it does not address.
/// `LOAD`/`STORE` build the same base in `emit_cb_base`, and `expand`/`copy`
/// use this one, so every emitter names a page the one way the IR means it:
/// `base + index * unit_bytes`.
fn push_cb_base(ops: &mut Vec<MirOp>, pool: &mut Pool, cb: Cb) -> Result<u8, ttStatus> {
    use crate::riscv::cb::{LIMIT, SIZE, STRIDE};
    let base = pool.take()?;
    let size = pool.take()?;
    let at = (u32::from(cb.0) * STRIDE) as i32;
    ops.push(MirOp::Lw {
        reg: base,
        base: reg::A6,
        at: at + LIMIT,
    });
    ops.push(MirOp::Lw {
        reg: size,
        base: reg::A6,
        at: at + SIZE,
    });
    ops.push(MirOp::IArith {
        op: IOp::Sub,
        d: base,
        a: base,
        b: size,
    });
    pool.give(size);
    Ok(base)
}

/// The byte address an `expand`/`expand_pull` moves: the cb's page `offset`,
/// which is the page `load`/`store`/`copy` name (`base + index * unit_bytes`),
/// on both the leader's source and every receiver's landing page. A constant
/// index folds to one add; a run-time one is evaluated on this mover's own loop
/// counters, so `offset` may be a loop expression (a block slot).
fn expand_block_addr(
    k: &Kernel,
    plan: &Plan,
    param: &BTreeMap<OpId, u32>,
    loops: &[OpId],
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    cb: Cb,
    offset: OpId,
    page_bytes: u32,
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
) -> Result<u8, ttStatus> {
    let addr = push_cb_base(ops, pool, cb)?;
    match k.const_i32(offset) {
        Some(n) if n >= 0 => {
            let bytes = u32::try_from(n)
                .ok()
                .and_then(|n| n.checked_mul(page_bytes))
                .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
            if bytes != 0 {
                let at = pool.take()?;
                ops.push(MirOp::Li {
                    reg: at,
                    value: bytes,
                });
                ops.push(MirOp::IArith {
                    op: IOp::Add,
                    d: addr,
                    a: addr,
                    b: at,
                });
                pool.give(at);
            }
        }
        _ => {
            let index = pool.take()?;
            scalar_with(
                k,
                ops,
                param,
                loops,
                offset,
                index,
                pool,
                &MOVER_INDEX,
                plan,
                cbs,
            )?;
            let scale = pool.take()?;
            ops.push(MirOp::Li {
                reg: scale,
                value: page_bytes,
            });
            ops.push(MirOp::IArith {
                op: IOp::Mul,
                d: index,
                a: index,
                b: scale,
            });
            ops.push(MirOp::IArith {
                op: IOp::Add,
                d: addr,
                a: addr,
                b: index,
            });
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
#[allow(clippy::too_many_arguments)]
fn emit_request(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    inbound: bool,
    cb: Cb,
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
    if target == Target::Quasar {
        return emit_request_quasar(
            ops, pool, inbound, cb, block, bytes, page, within, cb_offset,
        );
    }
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
    let bias = if inbound {
        cmd_buf_bias(CMD_BUF_READ)
    } else {
        0
    };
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
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: page,
            a: page,
            b: offset,
        });
    }
    // The page a block's copy fills, as a byte offset from the reservation's
    // base: `copy 32,32 %ba [3]` fills page 3. It is added here rather than
    // carried as a register so it costs nothing while the request's addresses
    // are being resolved, which is where the mover's pool is tightest.
    if let Some(bytes) = cb_page {
        let step = pool.take()?;
        ops.push(MirOp::Li {
            reg: step,
            value: bytes,
        });
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: page,
            a: page,
            b: step,
        });
        pool.give(step);
    }
    // The page a block's copy fills, when the index is a loop value: the page
    // must be placed by `index * page_bytes` on top of the reservation's reg::T5,
    // because the base only moves per circular-buffer operation. tt-metal's reader walks a block
    // exactly this way (`cb_reserve_back(in0_block_num_tiles)` then one
    // `noc_async_read_page` per tile, `reader_bmm_tile_layout.cpp`).
    if let Some(offset) = cb_page_reg {
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: page,
            a: page,
            b: offset,
        });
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
        ops.push(MirOp::Sw {
            value,
            base: reg::T5,
            at: at as i32,
        });
    }
    pool.give(lo);
    pool.give(hi);
    // tt-metal's `noc_reads_num_issued[noc] += 1` for a read and
    // `noc_nonposted_writes_acked[noc] += 1` for a write: the software count is
    // advanced at issue, so the barrier's target is ahead of the NIU counter
    // until the response or acknowledgement arrives.
    ops.push(MirOp::Increment { reg: reg::S5 });
    let ctrl = if inbound { CMD_RD } else { CMD_WR } | RESP_MARKED | STATIC_VC_1;
    let words = [
        (
            (crate::mover::TXN.index() as u32) << 10,
            initiator::PACKET_TAG,
        ),
        (ctrl, initiator::CTRL),
        (bytes, initiator::AT_LEN_BE),
    ];
    for (word, at) in words {
        ops.push(MirOp::Li {
            reg: page,
            value: word,
        });
        ops.push(MirOp::Sw {
            value: page,
            base: reg::T5,
            at: at as i32,
        });
    }
    ops.push(MirOp::Sw {
        value: reg::ZERO,
        base: reg::T5,
        at: initiator::AT_DATA as i32,
    });
    ops.push(MirOp::Li {
        reg: page,
        value: 1,
    });
    ops.push(MirOp::Sw {
        value: page,
        base: reg::T5,
        at: initiator::CMD_CTRL as i32,
    });
    // The request is not waited for here: the cb's circular-buffer operation ([`drain_niu`]) is
    // where the page changes hands, so a block's requests are in flight
    // together (tt-metal's `reader_bmm_tile_layout.cpp`: issue a block, one
    // barrier, one push).
    pool.give(page);
    add_imm(ops, reg::T5, -bias);
    Ok(())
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
fn emit_request_quasar(
    ops: &mut Vec<MirOp>,
    pool: &mut Pool,
    inbound: bool,
    cb: Cb,
    block: i32,
    bytes: u32,
    page: u8,
    within: Option<u8>,
    cb_offset: Option<u8>,
) -> Result<(), ttStatus> {
    use crate::quasar_mover::{
        MISC_WRITE, READ_BUFFER, REQ_VC, RESP_VC_READ, RESP_VC_WRITE, WRITE_BUFFER, register,
    };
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
    fn staged(
        ops: &mut Vec<MirOp>,
        pool: &mut Pool,
        buffer: u8,
        register: u8,
        value: u32,
    ) -> Result<(), ttStatus> {
        let tmp = pool.take()?;
        ops.push(MirOp::Li { reg: tmp, value });
        ops.push(MirOp::CmdbufWrReg {
            buffer,
            register,
            value: tmp,
        });
        pool.give(tmp);
        Ok(())
    }
    // The transaction's kind and its two virtual channels, which tt-metal stages
    // first so that an address register is never live while they are formed.
    staged(
        ops,
        pool,
        buffer,
        register::MISC,
        if inbound { 0 } else { MISC_WRITE },
    )?;
    staged(ops, pool, buffer, register::REQ_VC, REQ_VC)?;
    staged(
        ops,
        pool,
        buffer,
        register::RESP_VC,
        if inbound { RESP_VC_READ } else { RESP_VC_WRITE },
    )?;
    // A parameter is one base and one page: the address is resolved on the
    // core from the page index and the head's channel table. See
    // [`interleaved_address`].
    let (lo, hi) = interleaved_address(ops, pool, block, page, bytes, within, None)?;
    let page = push_cb_base(ops, pool, cb)?;
    if let Some(offset) = cb_offset {
        ops.push(MirOp::IArith {
            op: IOp::Add,
            d: page,
            a: page,
            b: offset,
        });
    }
    // This tile's packed coordinate, which a transaction names as its local
    // end. `t3` is the mover's reserved coordinate register — the same one
    // Blackhole's request writes its high words from, loaded in that prologue
    // and here on demand, because the staging below already holds every register
    // the pool has.
    let me = reg::T3;
    ops.push(MirOp::LoadArg { reg: me, arg: 12 });
    // The remote end carries the coordinate that names its tile; the local end
    // carries this one.
    let (src_addr, src_coord, dst_addr, dst_coord) = if inbound {
        (lo, hi, page, me)
    } else {
        (page, me, lo, hi)
    };
    for (register, value) in [
        (register::SRC_ADDR, src_addr),
        (register::SRC_COORD, src_coord),
        (register::DEST_ADDR, dst_addr),
        (register::DEST_COORD, dst_coord),
    ] {
        ops.push(MirOp::CmdbufWrReg {
            buffer,
            register,
            value,
        });
    }
    pool.give(lo);
    pool.give(hi);
    staged(ops, pool, buffer, register::LEN_BYTES, bytes)?;
    ops.push(MirOp::CmdbufIssue { buffer });
    // The hardware has taken the request: wait for the transfer to land.
    ops.push(MirOp::RoccPoll {
        write: !inbound,
        reg: page,
    });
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
fn drain_niu(m: &mut MachineKernel, core: Core) {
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
        Core::Writer => MirOp::NiuWritesFlushed {
            acked: tt_isa::arch::blackhole::noc::niu::WR_ACK_RECEIVED as i32,
            issued: reg::S5,
            outstanding: tt_isa::arch::blackhole::noc::niu::reqs_outstanding(crate::mover::TXN)
                as i32,
        },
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
fn same_nest(k: &Kernel, a: &[OpId], b: &[OpId]) -> Result<bool, ttStatus> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b) {
        if x == y {
            continue;
        }
        let (Op::Loop { bound: ba, .. }, Op::Loop { bound: bb, .. }) = (k.at(*x), k.at(*y)) else {
            return Err(crate::status::internal_bug(
                "lower: a recorded expand nest is not a loop",
            ));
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
fn niu_drain() -> MirOp {
    // A read barrier is tt-metal's `noc_async_read_barrier`: every read this
    // NIU issued has answered (`ncrisc_noc_reads_flushed`). The per-ID
    // `REQS_OUTSTANDING` counter is write completion -- a broadcast leaves it
    // at `1 - recipients` -- so it is not this barrier's counter, and a launch
    // that found it non-zero would spin on a value nothing will clear.
    use tt_isa::arch::blackhole::noc::niu;
    MirOp::NiuReadsFlushed {
        received: niu::RD_RESP_RECEIVED as i32,
        // The reader's issued count, seeded from this same counter when the
        // program starts and stepped by every `emit_request` (`s5` is outside
        // both the mover's loop pairs and its request pool).
        issued: reg::S5,
    }
}

/// The L1 address of the page a lane index reads its bases out of, and the width
/// of one element there: the page the `load` names, on a one-page cb. A deeper
/// cb's pointer moves at run time, so its page is refused rather than read
/// from one that only happens to be there.
fn index_page(
    k: &Kernel,
    plan: &Plan,
    cbs: &crate::slab::Slab<Cb, crate::mir::CbInfo>,
    value: OpId,
) -> Result<(u32, u32), ttStatus> {
    let (buffer, offset) = match *k.at(value) {
        Op::Load { buffer, offset, .. } => (buffer, offset),
        _ => {
            eprintln!(
                "libskamandros: {}: lane base page of {value}: {:?} is not a load",
                ttStatus::TT_TODO_MULTI_LANE,
                k.at(value)
            );
            return Err(ttStatus::TT_TODO_MULTI_LANE);
        }
    };
    let (dtype, len) = match *k.at(buffer) {
        Op::Cb { dtype, len, .. } => (dtype, len),
        _ => {
            eprintln!(
                "libskamandros: {}: lane base page {value} loads from {buffer}, which is {:?}, not a cb",
                ttStatus::TT_ERROR_NOT_A_BUFFER,
                k.at(buffer)
            );
            return Err(ttStatus::TT_ERROR_NOT_A_BUFFER);
        }
    };
    if len != 1 {
        let _ = (value, len);
        eprintln!(
            "libskamandros: {}: lane base page {value} names a cb of {len} pages; a mover reads a one-page cb",
            ttStatus::TT_TODO_LOOP_ADDRESS
        );
        return Err(ttStatus::TT_TODO_LOOP_ADDRESS);
    }
    let cb = *plan
        .cb
        .get(&buffer)
        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let cb = cbs.get(cb).ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)?;
    let el = dtype.bytes();
    let units = k
        .const_i32(offset)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(ttStatus::TT_TODO_LOOP_ADDRESS)?;
    let bytes = units
        .checked_mul(el)
        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    let base = cb
        .base
        .checked_add(bytes)
        .ok_or(ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW)?;
    Ok((base, el))
}

/// Follow a bitcast to the value that owns the `Dst` slot: a bitcast has no
/// home of its own. The definition is the value itself, so this is a walk of
/// the chain, not a table.
fn unary(op: UOp, at: OpId) -> Result<UnarySfpOp, ttStatus> {
    match op {
        UOp::Neg => Ok(UnarySfpOp::Neg),
        UOp::Abs => Ok(UnarySfpOp::Abs),
        UOp::BitNot => Ok(UnarySfpOp::BitNot),
        other => {
            let _ = (at, other);
            eprintln!(
                "libskamandros: {}: unary {other:?} at {at} has no SFPU instruction",
                ttStatus::TT_TODO_UNARY_SFPU
            );
            Err(ttStatus::TT_TODO_UNARY_SFPU)
        }
    }
}

fn binary(op: BOp, at: OpId) -> Result<BinarySfpOp, ttStatus> {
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
            eprintln!(
                "libskamandros: {}: binary {other:?} at {at} has no SFPU instruction",
                ttStatus::TT_TODO_BINARY_SFPU
            );
            Err(ttStatus::TT_TODO_BINARY_SFPU)
        }
    }
}

/// The lane sequence that converts `a` into `d`. A conversion is not one
/// instruction, so the machine IR carries the instructions it is made of; `t`
/// is the one scratch lane the sequence needs. Every lane the sequence names
/// is an operand of some op, which is what lets the allocation passes see and
/// reuse them.
fn cast_lanes(from: DType, to: DType, a: LReg, d: LReg, t: LReg) -> Result<Vec<MirOp>, ttStatus> {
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
    let zero = LReg(tt_isa::arch::blackhole::sfpu::LREG_ZERO as u16);
    let mut out: Vec<MirOp> = Vec::new();
    match (from, to) {
        (DType::F32, DType::F32) | (DType::I32, DType::I32) | (DType::Bool, DType::Bool) => {
            out.push(MirOp::SfpMov { a, d });
        }
        (DType::I32, DType::F32) => {
            // Two's complement to sign-magnitude, then sign-magnitude to FP32
            // (round to nearest even) -- the pair tt-metal's
            // `_calculate_typecast_int32_to_fp32_` splits into abs/cast/setsgn.
            out.push(MirOp::SfpCast {
                mod1: CAST_INT32_TO_SM32,
                a,
                d: t,
            });
            out.push(MirOp::SfpCast {
                mod1: CAST_INT32_TO_FP32_RNE,
                a: t,
                d,
            });
        }
        (DType::F32, DType::I32) => {
            // The exponent's lane flags decide which lanes saturate, so the
            // condition mask is on for the whole sequence.
            out.push(MirOp::SfpEncc {
                first: 3,
                second: 0,
                mod1: MASK_ON,
            });
            out.push(MirOp::LaneConst { lreg: d, bits: 0 });
            out.push(MirOp::SfpExexp {
                mod1: EXEXP_CC_SGN_COMP,
                a,
                d: t,
            });
            // Saturated lanes keep `INT_MIN` (`0x8000_0000`).
            out.push(MirOp::LaneConst {
                lreg: d,
                bits: 0x8000_0000,
            });
            out.push(MirOp::SfpIadd {
                imm: (-31i32 & 0xfff) as u32,
                a: t,
                d: t,
                mod1: IADD_ARG_IMM,
            });
            out.push(MirOp::SfpIadd {
                imm: 8,
                a: t,
                d: t,
                mod1: IADD_ARG_IMM | IADD_CC_NONE,
            });
            out.push(MirOp::SfpExman { mod1: 0, a, d });
            out.push(MirOp::SfpShft {
                mod1: 0,
                amount: t,
                a: d,
                d,
            });
            out.push(MirOp::SfpEncc {
                first: 0,
                second: 0,
                mod1: ENCC_ALL,
            });
            out.push(MirOp::SfpSetcc { mod1: 0, a });
            out.push(MirOp::SfpIadd {
                imm: 0,
                a: zero,
                d,
                mod1: IADD_2SCOMP_LREG_DST | IADD_CC_NONE,
            });
            out.push(MirOp::SfpEncc {
                first: 2,
                second: 0,
                mod1: MASK_ON,
            });
        }
        (DType::Bool, DType::I32) | (DType::Bool, DType::F32) => {
            // A comparison's true has the sign bit set and its false is zero,
            // so a logical shift by 31 is the C value: one or zero. A negative
            // amount in the lane is a right shift.
            out.push(MirOp::LaneConst {
                lreg: t,
                bits: (-31i32) as u32,
            });
            out.push(MirOp::SfpShft {
                mod1: 0,
                amount: t,
                a,
                d,
            });
            if to == DType::F32 {
                out.push(MirOp::SfpCast {
                    mod1: CAST_INT32_TO_FP32_RNE,
                    a: d,
                    d,
                });
            }
        }
        (_, DType::Bool) => {
            // `x != 0`, with `-1.0f` as the true a comparison writes.
            out.push(MirOp::SfpEncc {
                first: 3,
                second: 0,
                mod1: MASK_ON,
            });
            let cond = if from == DType::F32 {
                // `|x|` first: `-0.0` is zero and a NaN is not.
                out.push(MirOp::UnarySfp {
                    op: UnarySfpOp::Abs,
                    a,
                    d: t,
                });
                t
            } else {
                a
            };
            out.push(MirOp::SfpMov { a: zero, d });
            out.push(MirOp::SfpSetcc {
                mod1: SETCC_NE0,
                a: cond,
            });
            out.push(MirOp::LaneConst {
                lreg: d,
                bits: 0xbf80_0000,
            });
            out.push(MirOp::SfpEncc {
                first: 2,
                second: 0,
                mod1: MASK_ON,
            });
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
            eprintln!(
                "libskamandros: {}: cast {from:?} -> {to:?}: no bf16 lane conversion is written",
                ttStatus::TT_TODO_CAST
            );
            return Err(ttStatus::TT_TODO_CAST);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mover role resolves its page indices with a scratch pool, and the
    /// movers count their loops in `a1`/`a2` then `a3`/`a4` ([`MOVER_PAIRS`]).
    /// `a3` was in both `SCRATCH` and `STAGE_POOL`, so a page index resolved
    /// inside a nested mover loop took the loop's own index register and
    /// overwrote it: every later trip of that loop, and every later read of the
    /// induction, used the clobbered value. The chunked scan
    /// (`gdn_chunk::scan_all_tiles`) came out with all 768 output pages wrong
    /// and its state carry broken, and was bit-exact as soon as the inner index
    /// was a constant. `Pool::mover` is what keeps this from coming back.
    #[test]
    fn a_mover_scratch_pool_never_hands_out_a_loop_counter() {
        for regs in [&MOVER_POOL[..], &SCRATCH[..], &STAGE_POOL[..]] {
            let pool = Pool::mover(regs);
            for (index, limit) in MOVER_PAIRS {
                assert!(
                    !pool.free.contains(&index),
                    "a mover scratch pool handed out the loop index {index}"
                );
                assert!(
                    !pool.free.contains(&limit),
                    "a mover scratch pool handed out the loop limit {limit}"
                );
            }
        }
        // Filtering must not empty a pool a mover actually resolves with. It
        // does leave `SCRATCH` too small (`a2` is the movers' depth-0 limit),
        // which is the second reason a mover never shares it: the mover call
        // sites resolve with [`MOVER_POOL`], whose ten registers are all outside
        // [`MOVER_PAIRS`].
        assert_eq!(Pool::mover(&MOVER_POOL).free.len(), MOVER_POOL.len());
        assert!(Pool::mover(&STAGE_POOL).free.len() >= 3);
        assert!(Pool::mover(&SCRATCH).free.len() * 4 < SCRATCH.len() * 3);
    }

    /// A writer copy draining an expand-delivered page is refused at
    /// lowering with `TT_TODO_COLLECTIVE`: the drain path cannot be paced
    /// (two-core arrival never pairs on silicon), and a hang that compiles
    /// must not exist. Regression pin for the row-fanout wedge.
    #[test]
    fn a_writer_drain_of_an_expanded_cb_is_refused() {
        const PROGRAM: &str = "\
%nx = const i32 2
%ny = const i32 1
%in = param f32 2048
%out = param f32 2048
%b = buffer f32 32,32
%x = grid.x
%y = grid.y
%row = mul %y %nx
%t = add %row %x
copy 32,32 %b [0] = %in [%t] cores <0, ..>
expand %b [0] [1] <.., ..> from <0, ..>
copy 32,32 %out [%t] = %b [0]
grid %nx,%ny
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::unroll::unroll(&k).expect("unroll");
        let k = crate::unfold::unfold(&k).expect("unfold");
        let k = crate::fuse_matmul_transpose::fuse_matmul_transpose(&k).expect("transpose");
        let mut k = crate::mover::add_movers(&k).expect("the movers are added");
        k.sync_cbs().expect("cbs");
        crate::lock_dst::lock_dst(&mut k).expect("dst locks");
        assert_eq!(
            k.lower().map(|_| ()),
            Err(ttStatus::TT_TODO_COLLECTIVE),
            "a writer drain of an expanded cb must refuse, not launch into a wedge"
        );
    }

    /// `matmul`, the fill and the SFPU all write `Dst` rows the packer reads.
    /// Once a `store_to` has offered its section, the next `Dst` write must wait
    /// for the packer to release it — otherwise the write lands while the pack is
    /// still reading. `reg_sync` derives that semaphore from the accesses: the packer
    /// posts after its pack, the math thread takes before its next write, and
    /// the post is guarded by the back-pressure wait.
    #[test]
    fn a_dst_write_after_a_post_waits_for_the_packer() {
        const PROGRAM: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%out = param f32 2048
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
store 32,32 %m = %zero
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [1] = %bo [0]
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        let mut m = k.lower().expect("it lowers");
        crate::optimize::reg_sync(&mut m).expect("the syncs are placed");
        let ops: Vec<(Core, MirOp)> = m.ops.clone();
        let pack = ops
            .iter()
            .position(|(role, op)| *role == Core::Pack && matches!(op, MirOp::SetPackOffset { .. }))
            .expect("the first store packs") as usize;
        let release = ops[pack..]
            .iter()
            .position(|(_, op)| matches!(op, MirOp::SemPost { .. }))
            .map(|i| i + pack)
            .expect("the packer releases the slot it read");
        let sem = match ops[release].1 {
            MirOp::SemPost { sem } => sem,
            _ => unreachable!("an index found by the SemPost match"),
        };
        // The counter is four bits, so the producer waits below its maximum
        // before it posts.
        assert!(
            matches!(ops[release - 1].1, MirOp::SemWaitFree { sem: s } if s == sem),
            "no back-pressure wait before the post: {:?}",
            ops[release - 1]
        );
        // The next epoch's first write to that slot takes the same edge first.
        let next_write = ops[release..]
            .iter()
            .position(|(role, op)| {
                *role == Core::Math && matches!(op, MirOp::Mvmul { .. } | MirOp::Sfpstore { .. })
            })
            .map(|i| i + release)
            .expect("the second matmul writes Dst again");
        assert!(
            ops[release..next_write].iter().any(|(role, op)| {
                *role == Core::Math && matches!(op, MirOp::SemWait { sem: s, .. } if *s == sem)
            }),
            "a Dst write follows the packer's release with no take"
        );
    }

    /// A broadcast is an FPU op, and the FPU's `Src` path takes `f32` and
    /// `bf16` only: an integer broadcast has to go through the SFPU, which is
    /// not lowered. It must be reported as that route's TODO, never routed
    /// through the FPU.
    #[test]
    fn an_integer_broadcast_is_refused_as_an_sfpu_todo() {
        const PROGRAM: &str = "\
grid 1,1
%pi = param i32 1024
%po = param i32 1024
%bi = buffer i32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %pi [0]
load 32,32 %t = %bi [0]
load 1,1 %s = %bi [0]
%d = add %t %s
store 32,32 %bo [0] = %d
copy 32,32 %po [0] = %bo [0]
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        assert_eq!(
            k.lower().expect_err("an integer broadcast has no path"),
            ttStatus::TT_TODO_BROADCAST_SFPU
        );
    }

    /// A computed `i32` scalar feeding a lane op is staged, not refused: the
    /// unpacker evaluates the cone per trip of the definition loop, publishes
    /// one page, and stages it into a `Dst` home the lane body reads.
    /// (`gemm4_prefill_blocked` n_sub 2/1: `%sh = mul %fld %c4`.)
    #[test]
    fn a_computed_scalar_shift_amount_takes_the_lane_path() {
        const PROGRAM: &str = "\
grid 1,1
%pw = param i32 8192
%po = param i32 8192
%bw = buffer i32 32,32
%bo = buffer i32 32,32
%c4 = const i32 4
%n = const i32 8
%k = loop %n
  %sh = mul %k %c4
  copy 32,32 %bw [0] = %pw [%k]
  load 32,32 %w = %bw [0]
  %q = bitshiftright %w %sh
  store 32,32 %bo [0] = %q
  copy 32,32 %po [%k] = %bo [0]
endloop
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        let m = k.lower().expect("a computed shift amount stages");
        // The shift encoding negates the amount in its own lane, so the
        // staged amount is re-loaded per row from row 0 (32 sweeps), exactly
        // like a constant amount -- never hoisted.
        let loads = m
            .ops
            .iter()
            .filter(|(role, op)| {
                *role == Core::Math
                    && matches!(
                        op,
                        MirOp::Sfpload {
                            lreg: LReg(2),
                            at: 0,
                            ..
                        }
                    )
            })
            .count();
        assert_eq!(loads, 32, "a staged shift amount reloads per row");
        // And through the whole pipeline: the staged publish's semaphores must pace.
        crate::compile::compile(&k, crate::mir::Target::Blackhole)
            .expect("the staged program compiles");
    }

    /// The publish is general: any reader-cloneable cone feeding any lane op,
    /// not shifts only. An `i32` add of a tile and a computed scalar takes the
    /// same staged path.
    #[test]
    fn a_computed_scalar_addend_takes_the_lane_path() {
        const PROGRAM: &str = "\
grid 1,1
%pw = param i32 8192
%po = param i32 8192
%bw = buffer i32 32,32
%bo = buffer i32 32,32
%ctwo = const i32 2
%n = const i32 8
%k = loop %n
  %two = mul %k %ctwo
  copy 32,32 %bw [0] = %pw [%k]
  load 32,32 %w = %bw [0]
  %s = add %w %two
  store 32,32 %bo [0] = %s
  copy 32,32 %po [%k] = %bo [0]
endloop
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        let m = k.lower().expect("a computed addend stages");
        // An add preserves its lanes, so the staged addend hoists: one row-0
        // load for the whole sweep.
        let loads = m
            .ops
            .iter()
            .filter(|(role, op)| {
                *role == Core::Math
                    && matches!(
                        op,
                        MirOp::Sfpload {
                            lreg: LReg(2),
                            at: 0,
                            ..
                        }
                    )
            })
            .count();
        assert_eq!(loads, 1, "a staged addend hoists to one row-0 load");
        crate::compile::compile(&k, crate::mir::Target::Blackhole)
            .expect("the staged program compiles");
    }

    /// The publish sits at the innermost loop enclosing every lane use, so a
    /// scalar defined in an outer loop and read in an inner one stages once
    /// per inner trip while the sweeps read the `Dst` home.
    #[test]
    fn a_computed_scalar_stages_once_per_use_trip() {
        const PROGRAM: &str = "\
grid 1,1
%pw = param i32 8192
%po = param i32 8192
%bw = buffer i32 32,32
%bo = buffer i32 32,32
%c4 = const i32 4
%ns = const i32 2
%nk = const i32 8
%s = loop %ns
  %sh = mul %s %c4
  %k = loop %nk
    copy 32,32 %bw [0] = %pw [%k]
    load 32,32 %w = %bw [0]
    %q = bitshiftright %w %sh
    store 32,32 %bo [0] = %q
    copy 32,32 %po [%k] = %bo [0]
  endloop
endloop
";
        let k = Kernel::parse(PROGRAM).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        k.lower().expect("a nested computed shift amount stages");
        crate::compile::compile(&k, crate::mir::Target::Blackhole)
            .expect("the staged program compiles");
    }

    /// A packed-scale page-read scalar (`load 1,1`) feeding a lane op stages
    /// like a computed scalar: the unpacker evaluates the read per trip of
    /// the use loop and replicates the word. Fixture:
    /// `programs/fp8_gather_f0.ir`, emitted verbatim by qwen35-tt's
    /// `embed::gather_fp8_program(4, 5120, 0)` (field 0 of the fp8
    /// embedding gather: `%sc` is lane `(v%8)*4` of the packed scale row,
    /// `%sv = mul %vv %sc` its lane use).
    #[test]
    fn a_packed_scale_page_read_takes_the_lane_path() {
        let text = include_str!("../programs/fp8_gather_f0.ir");
        let k = Kernel::parse(text).expect("it parses");
        k.verify().expect("it verifies");
        let k = crate::mover::add_movers(&k).expect("the movers are added");
        crate::compile::compile(&k, crate::mir::Target::Blackhole)
            .expect("the packed-scale gather compiles");
    }

    /// `within` is the span-membership test every `expand` leader and receiver
    /// runs: `1` when `lo <= v <= hi`. It used to check only the upper bound,
    /// so a core below `lo` counted as inside: it then waited as a receiver
    /// for a page whose rectangle never names it, and the launch never
    /// finished (K-split chunks=2 on the 12-column card, whose spans start
    /// above column 0). The lower bound is its own check, ANDed with the
    /// upper one.
    #[test]
    fn within_checks_both_bounds() {
        // One site block: the value and the bounds live at these offsets of
        // the base the test hands `within` directly.
        const SBASE: u8 = 20;
        const V: u32 = 100;
        const LO: u32 = 104;
        const HI: u32 = 108;
        fn run(v: i32, lo: i32, hi: i32) -> u32 {
            let mut pool = Pool::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
            let mut ops = Vec::new();
            let out = within(&mut ops, &mut pool, SBASE, V, LO, HI).expect("within emits");
            // The sequence is plain RISC-V over one scratch block, so it runs
            // here exactly as the mover would run it there.
            let mut mem: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
            mem.insert(V, v as u32);
            mem.insert(LO, lo as u32);
            mem.insert(HI, hi as u32);
            let mut regs = [0u32; 32];
            for op in &ops {
                match *op {
                    MirOp::Li { reg, value } => regs[reg as usize] = value,
                    MirOp::Lw { reg, base, at } => {
                        let addr = regs[base as usize].wrapping_add(at as u32);
                        regs[reg as usize] = mem.get(&addr).copied().unwrap_or(0xdead_beef);
                    }
                    MirOp::Sw { value, base, at } => {
                        let addr = regs[base as usize].wrapping_add(at as u32);
                        mem.insert(addr, regs[value as usize]);
                    }
                    MirOp::IArith { op, d, a, b } => {
                        let (x, y) = (regs[a as usize], regs[b as usize]);
                        regs[d as usize] = match op {
                            IOp::Sub => x.wrapping_sub(y),
                            IOp::Slt => u32::from((x as i32) < (y as i32)),
                            IOp::Eq => u32::from(x == y),
                            IOp::And => x & y,
                            other => panic!("within emits no {other:?}"),
                        };
                    }
                    other => panic!("within emits no {other:?}"),
                }
                regs[0] = 0; // x0 reads zero
            }
            regs[out as usize]
        }
        // Below, on, inside, on, above a two-column span; and a point span.
        assert_eq!(run(9, 10, 11), 0, "below the span is outside");
        assert_eq!(run(10, 10, 11), 1, "the low edge is inside");
        assert_eq!(run(11, 10, 11), 1, "the high edge is inside");
        assert_eq!(run(12, 10, 11), 0, "above the span is outside");
        assert_eq!(run(10, 10, 10), 1, "a point span holds its cell");
        assert_eq!(run(9, 10, 10), 0, "below a point span is outside");
        assert_eq!(run(11, 10, 10), 0, "above a point span is outside");
        assert_eq!(run(0, 0, 11), 1, "column 0 of a full row is inside");
    }

    /// One `SFPLOAD` covers four `Dst` rows × eight columns (even or odd), so
    /// a row body's 32 elements need the even half and the odd half: the row
    /// walks `[0, 2]`, two halves of the same four-row group.
    #[test]
    fn a_row_lane_body_walks_both_column_halves() {
        let at = crate::ir::OpId(0);
        assert_eq!(
            sfp_rows(RegShape::Row, at).unwrap(),
            vec![0, 2],
            "a row loads its even columns and its odd columns"
        );
    }
}

/// One `32x32` tile's product, tt-metal's `matmul_tiles`: A's four faces and
/// B's, the Matrix Unit's fidelity phases, and the accumulator tile the result
/// is added into. A block matmul is this sequence repeated per tile.
#[allow(clippy::too_many_arguments)]
/// One tile of a `matmul`, into `acc_reg`: A's page and B's page at the
/// addresses given, the eight `MVMUL`s of the two fidelity phases and the two
/// `SrcB` halves, the address-modifier bank it walks with, and the `Src` rows
/// reset. `finish` emits the hand-back the last tile of the product owes the
/// packer and the staged operands; a tile loop over K emits it once, after the
/// loop, so the loop body is only the tile itself.
#[allow(clippy::too_many_arguments)]
fn matmul_tile_faces(
    m: &mut MachineKernel,
    cb_a: Cb,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: Cb,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: Dst,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
) -> Result<(), ttStatus> {
    // Scratch for `mvmul_group`, which emits a run of math ops: the
    // run is appended to the one IR as it is produced.
    let mut math_scratch: Vec<MirOp> = Vec::new();
    // The page each unpacker is already pointed at (unit 1 = A, unit 0 = B).
    let mut base_cache: [Option<(Cb, u32, Option<u8>)>; 2] = [None, None];
    // The unpack config each unit is already carrying.
    let mut cfg_cache: [Option<MirOp>; 2] = [None, None];
    // Both operands packed (`Bfp8_b`/`Bfp4_b`) is tt-metal's BFLOAT8_B row:
    // LoFi, one fidelity phase, not four (`GEMM_FLOPS.md:281`). A mixed
    // product (a `bf16` activation by an `bf8` weight) is not that row: the
    // single phase would truncate the wider operand's mantissa, so it keeps
    // HiFi4.
    let lofi = dt_a.is_packed() && dt_b.is_packed();
    // The Matrix Unit writes the accumulator's rows; `reg_sync`
    // places the wait for a packer that still reads them.
    // The Matrix Unit's address modifiers, fidelity phase and row
    // counters are this thread's `ThreadConfig` and RWC state. Every
    // word goes out as a whole `SETC16`, so an entry carrying several
    // fields of one word is composed here.
    for entry in [
        vec![(thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0u16)],
        vec![(thread::ADDR_MOD_DST_SEC0_DestIncr, 0)],
        vec![(thread::ADDR_MOD_AB_SEC1_SrcAIncr, 0)],
        vec![(thread::ADDR_MOD_DST_SEC1_FidelityIncr, 1)],
        // End of a group's first `SrcB` half: `SrcB` on eight rows,
        // phase back to 0.
        vec![
            (thread::ADDR_MOD_AB_SEC2_SrcBIncr, 8),
            (thread::ADDR_MOD_AB_SEC2_SrcBClear, 0),
        ],
        vec![
            (thread::ADDR_MOD_DST_SEC2_DestIncr, 0),
            (thread::ADDR_MOD_DST_SEC2_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC2_FidelityClear, 1),
        ],
        // End of a group that is not the `fi`'s last: phase and
        // `SrcB` back to 0.
        vec![
            (thread::ADDR_MOD_AB_SEC3_SrcBIncr, 0),
            (thread::ADDR_MOD_AB_SEC3_SrcBClear, 1),
        ],
        vec![
            (thread::ADDR_MOD_DST_SEC3_DestIncr, 0),
            (thread::ADDR_MOD_DST_SEC3_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC3_FidelityClear, 1),
        ],
        // End of an `fi`: as 3, and the `Dst` acc_reg on 32 rows for
        // the next `fi`.
        vec![
            (thread::ADDR_MOD_AB_SEC4_SrcBIncr, 0),
            (thread::ADDR_MOD_AB_SEC4_SrcBClear, 1),
        ],
        vec![
            (thread::ADDR_MOD_DST_SEC4_DestIncr, 32),
            (thread::ADDR_MOD_DST_SEC4_DestCR, 0),
            (thread::ADDR_MOD_DST_SEC4_FidelityClear, 1),
        ],
        vec![(thread::FIDELITY_BASE_Phase, 0)],
    ] {
        m.push(Core::Math, thread_word(&entry)?);
    }
    // Src rows and the `Dst` counter start at 0.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    // The accumulator's rows are added to, never cleared: an `acc`
    // holds whatever the program last put there, and zeroing it is a
    // `store_to %acc from %zero` the program writes itself.
    // One `(fi, k)` group: A's face `(fi, k)` into `SrcB`, B's two
    // faces `(k, 0)` and `(k, 1)` into `SrcA`. The unpacker and the
    // Matrix Unit alternate through the bank handover, so the two
    // roles interleave by ownership, not by instruction position.
    // A staged operand's page is published by the packer (T2) before
    // the unpacker reads it, and released after the last face.
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        }
    }
    for fi in 0..2u32 {
        for kk in 0..2u32 {
            unpack_bases_together(
                m,
                &mut base_cache,
                (cb_a, page_a, extra_a),
                (cb_b, page_b, extra_b),
            )?;
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: false,
                    u1: true,
                    z0: Some(2 * fi + kk),
                    z1: None,
                },
            );
            unpack_config_cached(
                m,
                &mut cfg_cache,
                MirOp::UnpackConfig {
                    unit: 1,
                    to_src: true,
                    dtype: dt_a,
                    haloize: false,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
                    unit: 1,
                    count: FACE_ELEMENTS,
                    flip: true,
                    addr_mode: 0,
                },
            );
            // B's first column face (`nf = 0`): with `b_transpose` the
            // operand is read transposed, so the face at (K-face `kk`,
            // N-face `nf`) is the untransposed page's face at (N-face
            // `nf`, K-face `kk`) -- tt-metal's "faces 1&2 need to be
            // swapped during read" (`llk_math_matmul.h:381-385`). The
            // within-face half of the transpose is the unpacker's
            // `haloize` (`_llk_unpack_AB_matmul_init_` sets
            // `THCON_SEC0_REG2_Haloize_mode`, `llk_unpack_AB_matmul.h:261`).
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: true,
                    u1: false,
                    z0: Some(if b_transpose { kk } else { 2 * kk }),
                    z1: None,
                },
            );
            unpack_config_cached(
                m,
                &mut cfg_cache,
                MirOp::UnpackConfig {
                    unit: 0,
                    to_src: true,
                    dtype: dt_b,
                    haloize: b_transpose,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
                    unit: 0,
                    count: FACE_ELEMENTS,
                    flip: true,
                    addr_mode: 0,
                },
            );
            mvmul_group(&mut math_scratch, acc_reg, 0, b_transpose, lofi);
            for op in math_scratch.drain(..) {
                m.push(Core::Math, op);
            }
            m.push(
                Core::Math,
                MirOp::Mvmul {
                    reg: acc_reg,
                    at: 8,
                    addr_mod: MATMUL_AM_GROUP,
                    flip_a: true,
                    flip_b: false,
                    b_transpose,
                    src_banks: 3,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::Setadczw {
                    w0: None,
                    w1: None,
                    u0: true,
                    u1: false,
                    // B's second column face (`nf = 1`).
                    z0: Some(if b_transpose { 2 + kk } else { 2 * kk + 1 }),
                    z1: None,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::Unpacr {
                    unit: 0,
                    count: FACE_ELEMENTS,
                    flip: true,
                    addr_mode: 0,
                },
            );
            mvmul_group(&mut math_scratch, acc_reg, 16, b_transpose, lofi);
            for op in math_scratch.drain(..) {
                m.push(Core::Math, op);
            }
            let end = if kk == 0 {
                MATMUL_AM_GROUP
            } else {
                MATMUL_AM_FI
            };
            m.push(
                Core::Math,
                MirOp::Mvmul {
                    reg: acc_reg,
                    at: 24,
                    addr_mod: end,
                    flip_a: true,
                    flip_b: true,
                    b_transpose,
                    src_banks: 3,
                },
            );
        }
    }
    if finish {
        matmul_finish(m, cb_a, stage_a, cb_b, stage_b);
    }
    Ok(())
}

const MATMUL_AM_PHASE: u32 = 1;
const MATMUL_AM_HALF: u32 = 2;
const MATMUL_AM_GROUP: u32 = 3;
const MATMUL_AM_FI: u32 = 4;

fn mvmul_group(role: &mut Vec<MirOp>, reg: Dst, at: u32, b_transpose: bool, lofi: bool) {
    // A packed operand runs LoFi, as tt-metal's BFLOAT8_B rows do
    // (`GEMM_FLOPS.md:281`, `MathFidelity.LoFi`): one MVMUL per face product
    // instead of the `fidelity` phases, which the phase's address-modifier
    // word replays (`llk_math_matmul.h:482`, `inner_loops = high_fidelity ?
    // fidelity : 1`). The phases' words only increment the fidelity counter
    // (they are the same word -- `MVMUL` with `ADDR_MOD_1`), so the product is
    // their terminal's word alone, which clears the counter again.
    if lofi {
        role.push(MirOp::Mvmul {
            reg,
            at,
            addr_mod: MATMUL_AM_HALF,
            flip_a: false,
            flip_b: false,
            b_transpose,
            src_banks: 3,
        });
        return;
    }
    for half in 0..2u32 {
        let phases = if half == 0 { 4 } else { 3 };
        for phase in 0..phases {
            let addr_mod = if half == 0 && phase + 1 == 4 {
                MATMUL_AM_HALF
            } else {
                MATMUL_AM_PHASE
            };
            role.push(MirOp::Mvmul {
                reg,
                at: at + 8 * half,
                addr_mod,
                flip_a: false,
                flip_b: false,
                b_transpose,
                src_banks: 3,
            });
        }
    }
}

fn matmul_tile_mop(
    m: &mut MachineKernel,
    cb_a: Cb,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: Cb,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: Dst,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
    first: bool,
) -> Result<(), ttStatus> {
    // The page each unpacker is already pointed at (unit 1 = A, unit 0 = B).
    let mut base_cache: [Option<(Cb, u32, Option<u8>)>; 2] = [None, None];
    // The unpack config each unit is carrying.
    let mut cfg_cache: [Option<MirOp>; 2] = [None, None];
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
    // `Dst` row is a config offset, `tile_index << 6`, written to
    // `DEST_TARGET_REG_CFG_MATH_Offset` (word 1), and `SETRWC(…, SET_D)` then
    // takes it into the counter. A six-bit counter cannot name the row itself.
    // `set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>`
    // (`cmath_common.h:267-284`, `llk_math_matmul.h:996`): the tile's register
    // is a config offset, `tile_index << 6`, added to the counter. The counters
    // themselves are where the init left them.
    m.push(
        Core::Math,
        MirOp::SetDstTarget { reg: acc_reg },
    );
    // A staged operand's page is published by the packer (T2) before the
    // unpacker reads it, and released after the last face.
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, MirOp::CbWait { cb, n: 1 });
        }
    }
    // tt-metal's execute side for the tile, `reuse_a` arm
    // (`llk_unpack_AB_matmul.h:399-414`): one `UNPACR` of the streamed operand
    // into `SrcB` (unpacker 1), then `TT_MOP(0, ct_dim - 1, unp_cfg_context ?
    // 0xff : 0)` (`:453`), whose `A0` slot unpacks the other operand's tile
    // from the replay. One output tile is `ct_dim = rt_dim = 1`, so the count
    // field is 0 and the context `0` mask runs the first replay half.
    unpack_bases_together(
        m,
        &mut base_cache,
        (cb_a, page_a, extra_a),
        (cb_b, page_b, extra_b),
    )?;
    // `_llk_unpack_AB_matmul_init_`'s counters and banks are written once per
    // block (`first`), ahead of the tile walk: every unpack here is a `Src`
    // unpack, so nothing between tiles reprograms the ADC run or the bank, and
    // tt-metal writes them in the init, not in each tile (`llk_unpack_AB_matmul.h:260-281`).
    if first {
        m.push(
            Core::Unpack,
            MirOp::Setadczw {
                w0: Some(0),
                w1: Some(0),
                u0: true,
                u1: true,
                z0: Some(0),
                z1: Some(0),
            },
        );
        for unit in [0u8, 1u8] {
            m.push(
                Core::Unpack,
                MirOp::SetadcxWord {
                    unit,
                    first: 0,
                    count: TILE_ELEMENTS,
                },
            );
        }
        for (unit, dtype, haloize) in [(1u8, dt_a, false), (0u8, dt_b, b_transpose)] {
            unpack_config_cached(
                m,
                &mut cfg_cache,
                MirOp::UnpackConfig {
                    unit,
                    to_src: true,
                    dtype,
                    haloize,
                    add_dest_cntr: false,
                    ch1_z_stride: 0,
                },
            );
        }
    }
    m.push(
        Core::Unpack,
        MirOp::UnpacrWord {
            unit: 1,
            flip: true,
            addr_mode: 0,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::Mop {
            template: 0,
            count: 0,
            mask_lo: 0,
        },
    );
    // The tile's products in tt-metal's order (`matmul_configure_mop`,
    // `llk_math_matmul.h:415-458`): the four destination faces of a `SrcB`
    // face, accumulated over the two K faces. A packed product replays the
    // sequence once; HiFi walks one fidelity phase per pass (`inner_loops =
    // high_fidelity ? fidelity : 1`, `llk_math_matmul.h:482`).
    // The tile's product is the recorded sequence, run by the expander: the
    // `SETRWC` above positioned the destination, and the template walks rows
    // and faces from the counters (`ckernel_template::run`).
    if matmul_mop() {
        // `ckernel_template::run()` (`ckernel_template.h:338-341`): one
        // double-loop template run.
        m.push(
            Core::Math,
            MirOp::Mop {
                template: 1,
                count: 0,
                mask_lo: 0,
            },
        );
        // The end of the tile: the reused bank goes back to the unpacker and
        // all counters return to their base
        // (`TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F)`,
        // `llk_math_matmul.h:1022-1032`; `ct_dim >= rt_dim` reuses `SrcA`, so
        // `SrcB` is the bank released here and the template's end op released
        // `SrcA`).
        m.push(
            Core::Math,
            MirOp::Setrwc {
                src_a: 0,
                src_b: 0,
                dst: 0,
                flip_src_a: false,
                flip_src_b: true,
                dst_cr: false,
            },
        );
        // `DEST_TARGET` outlives the run, and every op whose rows are baked
        // expects the section start — that is what each such op's init does in
        // tt-metal (`set_dest_section_base<DstStart::StartZero>`,
        // `cmath_common.h:313-323`). Left at the tile's register, the next
        // lane store or fill would land one tile further on.
        m.push(
            Core::Math,
            MirOp::ThreadWord {
                addr: DEST_TARGET_REG_CFG_MATH_OFFSET,
                value: 0,
            },
        );
    }
    if false {
        // The last word of a fidelity pass only advances the phase; the
        // sources hand back after the final pass (`SETRWC(CLR_AB, SET_ABD_F)`,
        // `llk_math_matmul.h:504-527`).
        m.push(
            Core::Math,
            MirOp::Setrwc {
                src_a: 0,
                src_b: 0,
                dst: 0,
                flip_src_a: true,
                flip_src_b: true,
                dst_cr: false,
            },
        );
    }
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
#[allow(clippy::too_many_arguments)]
fn matmul_block_mop(
    m: &mut MachineKernel,
    cb_a: Cb,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: Cb,
    page_b: u32,
    extra_b: Option<u8>,
    acc_regs: &[Dst],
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
    let mut cfg_cache: [Option<MirOp>; 2] = [None, None];
    for (unit, dtype, haloize) in [(1u8, dt_a, false), (0u8, dt_b, b_transpose)] {
        unpack_config_cached(
            m,
            &mut cfg_cache,
            MirOp::UnpackConfig {
                unit,
                to_src: true,
                dtype,
                haloize,
                add_dest_cntr: false,
                ch1_z_stride: 0,
            },
        );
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
            m.push(
                Core::Unpack,
                MirOp::Li {
                    reg: *reg,
                    value: (page_a + i * a_k * page_bytes_a) / 16,
                },
            );
            if let Some(base) = extra_a {
                m.push(
                    Core::Unpack,
                    MirOp::IArith {
                        op: IOp::Add,
                        d: *reg,
                        a: *reg,
                        b: base,
                    },
                );
            }
        }
        m.push(
            Core::Unpack,
            MirOp::Li {
                reg: reg_b,
                value: page_b / 16,
            },
        );
        if let Some(base) = extra_b {
            m.push(
                Core::Unpack,
                MirOp::IArith {
                    op: IOp::Add,
                    d: reg_b,
                    a: reg_b,
                    b: base,
                },
            );
        }
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            m.push(role, MirOp::Loop { count: a_k });
        }
        for (row, reg_a) in row_regs.iter().enumerate() {
            let row = u32::try_from(row).map_err(|_| ttStatus::TT_INTERNAL_BUG)?;
            let mut base_cache: [Option<(Cb, u32, Option<u8>)>; 2] = [None, None];
            m.push(
                Core::Unpack,
                MirOp::SemPollBelow {
                    sem: SEM_UNPACK_SYNC,
                    bound: 2,
                },
            );
            unpack_bases_together(
                m,
                &mut base_cache,
                (cb_a, 0, Some(*reg_a)),
                (cb_b, 0, Some(reg_b)),
            )?;
            m.push(
                Core::Unpack,
                MirOp::UnpacrWord {
                    unit: 1,
                    flip: true,
                    addr_mode: 0,
                },
            );
            // The block's counters sit after the first `UNPACR` and before its
            // `MOP`, as the reference's loop body has them (`SETADCZW` at word
            // 33, between the unpack groups and the `MOP`), and they are
            // reprogrammed every trip like any other loop-body word.
            if row == 0 {
                m.push(
                    Core::Unpack,
                    MirOp::Setadczw {
                        w0: Some(0),
                        w1: Some(0),
                        u0: true,
                        u1: true,
                        z0: Some(0),
                        z1: Some(0),
                    },
                );
                for unit in [0u8, 1u8] {
                    m.push(
                        Core::Unpack,
                        MirOp::SetadcxWord {
                            unit,
                            first: 0,
                            count: TILE_ELEMENTS,
                        },
                    );
                }
            }
            m.push(
                Core::Unpack,
                MirOp::Mop {
                    template: 0,
                    count: (n_tiles - 1) as u8,
                    mask_lo: 0,
                },
            );
            m.push(
                Core::Unpack,
                MirOp::SemGet {
                    sem: SEM_UNPACK_SYNC,
                },
            );
            for j in 0..n_tiles {
                m.push(
                    Core::Math,
                    MirOp::SetDstTarget {
                        reg: acc_regs[usize::from((row * n_tiles + j) as u16)],
                    },
                );
                m.push(
                    Core::Math,
                    MirOp::Mop {
                        template: 1,
                        count: 0,
                        mask_lo: 0,
                    },
                );
            }
            m.push(
                Core::Math,
                MirOp::Setrwc {
                    src_a: 0,
                    src_b: 0,
                    dst: 0,
                    flip_src_a: false,
                    flip_src_b: true,
                    dst_cr: false,
                },
            );
        }
        m.push(
            Core::Unpack,
            MirOp::Li {
                reg: reg_step,
                value: page_bytes_a / 16,
            },
        );
        for reg in &row_regs {
            m.push(
                Core::Unpack,
                MirOp::IArith {
                    op: IOp::Add,
                    d: *reg,
                    a: *reg,
                    b: reg_step,
                },
            );
        }
        m.push(
            Core::Unpack,
            MirOp::Li {
                reg: reg_step,
                value: (n_tiles * page_bytes_b) / 16,
            },
        );
        m.push(
            Core::Unpack,
            MirOp::IArith {
                op: IOp::Add,
                d: reg_b,
                a: reg_b,
                b: reg_step,
            },
        );
        for role in [Core::Unpack, Core::Math, Core::Pack] {
            m.push(role, MirOp::EndLoop);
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
                m.push(
                    Core::Unpack,
                    MirOp::SemPollBelow {
                        sem: SEM_UNPACK_SYNC,
                        bound: 2,
                    },
                );
                // A fresh base cache per step: with the page offset in a register
                // the pair is the same tuple on every step, and a shared cache
                // would skip the write after the first.
                let mut base_cache: [Option<(Cb, u32, Option<u8>)>; 2] = [None, None];
                m.push(
                    Core::Unpack,
                    MirOp::Li {
                        reg: reg::A3,
                        value: pa / 16,
                    },
                );
                if let Some(base) = extra_a {
                    m.push(
                        Core::Unpack,
                        MirOp::IArith {
                            op: IOp::Add,
                            d: reg::A3,
                            a: reg::A3,
                            b: base,
                        },
                    );
                }
                m.push(
                    Core::Unpack,
                    MirOp::Li {
                        reg: reg::A4,
                        value: pb / 16,
                    },
                );
                if let Some(base) = extra_b {
                    m.push(
                        Core::Unpack,
                        MirOp::IArith {
                            op: IOp::Add,
                            d: reg::A4,
                            a: reg::A4,
                            b: base,
                        },
                    );
                }
                unpack_bases_together(
                    m,
                    &mut base_cache,
                    (cb_a, 0, Some(reg::A3)),
                    (cb_b, 0, Some(reg::A4)),
                )?;
                m.push(
                    Core::Unpack,
                    MirOp::UnpacrWord {
                        unit: 1,
                        flip: true,
                        addr_mode: 0,
                    },
                );
                if k == 0 && i == 0 {
        m.push(
            Core::Unpack,
            MirOp::Setadczw {
                w0: Some(0),
                w1: Some(0),
                u0: true,
                u1: true,
                z0: Some(0),
                z1: Some(0),
            },
        );
        for unit in [0u8, 1u8] {
            m.push(
                Core::Unpack,
                MirOp::SetadcxWord {
                    unit,
                    first: 0,
                    count: TILE_ELEMENTS,
                },
            );
        }
                }
                m.push(
                    Core::Unpack,
                    MirOp::Mop {
                        template: 0,
                        count: (n_tiles - 1) as u8,
                        mask_lo: 0,
                    },
                );
                m.push(
                    Core::Unpack,
                    MirOp::SemGet {
                        sem: SEM_UNPACK_SYNC,
                    },
                );
                // The row's products. `_llk_math_matmul_` writes one `MOP` per
                // output tile and hands the reused bank back after the row's last
                // one (`TTI_SETRWC(p_setrwc::CLR_B, ..., SET_ABD_F)`,
                // `llk_math_matmul.h:1004-1032`); the hand-back is what frees the
                // `Src` bank for the next row's unpack.
                for j in 0..n_tiles {
                    m.push(
                        Core::Math,
                        MirOp::SetDstTarget {
                            reg: acc_regs[usize::from((i * n_tiles + j) as u16)],
                        },
                    );
                    m.push(
                        Core::Math,
                        MirOp::Mop {
                            template: 1,
                            count: 0,
                            mask_lo: 0,
                        },
                    );
                }
                m.push(
                    Core::Math,
                    MirOp::Setrwc {
                        src_a: 0,
                        src_b: 0,
                        dst: 0,
                        flip_src_a: false,
                        flip_src_b: true,
                        dst_cr: false,
                    },
                );
            }
        }
    }
    // `DEST_TARGET` is section state: the ops whose rows are baked expect the
    // section start (`set_dest_section_base<DstStart::StartZero>`,
    // `cmath_common.h:313-323`).
    m.push(
        Core::Math,
        MirOp::ThreadWord {
            addr: DEST_TARGET_REG_CFG_MATH_OFFSET,
            value: 0,
        },
    );
    Ok(())
}

/// One tile of a `matmul`: tt-metal's per-face walk when the MOP is off
/// (`matmul_tile_faces`, the card-verified sequence) and the recorded
/// sixteen-`MVMUL` template when it is on (`matmul_tile_mop`).
#[allow(clippy::too_many_arguments)]
fn matmul_tile(
    m: &mut MachineKernel,
    cb_a: Cb,
    stage_a: bool,
    page_a: u32,
    extra_a: Option<u8>,
    cb_b: Cb,
    stage_b: bool,
    page_b: u32,
    extra_b: Option<u8>,
    acc_reg: Dst,
    dt_a: DType,
    dt_b: DType,
    b_transpose: bool,
    finish: bool,
    first: bool,
) -> Result<(), ttStatus> {
    if matmul_mop() {
        matmul_tile_mop(
            m, cb_a, stage_a, page_a, extra_a, cb_b, stage_b, page_b, extra_b, acc_reg, dt_a,
            dt_b, b_transpose, finish, first,
        )
    } else {
        matmul_tile_faces(
            m, cb_a, stage_a, page_a, extra_a, cb_b, stage_b, page_b, extra_b, acc_reg, dt_a,
            dt_b, b_transpose, finish,
        )
    }
}

/// The end of a product's last tile: the Matrix Unit advanced the thread's
/// `Dst` counter as it walked the accumulator, and an `SFPLOAD`/`SFPSTORE`
/// address is relative to it, so the counter goes back to 0. Its writes are
/// still in flight, so the accumulator is not readable (the pack follows on
/// T2) until the unit drains.
fn matmul_finish(m: &mut MachineKernel, cb_a: Cb, stage_a: bool, cb_b: Cb, stage_b: bool) {
    m.push(Core::Math, MirOp::WaitMatrix);
    for (cb, staged) in [(cb_a, stage_a), (cb_b, stage_b)] {
        if staged {
            m.push(Core::Unpack, MirOp::CbPop { cb, n: 1 });
        }
    }
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
}

/// The bytes of one page of a cb, for a block's per-tile page step.
fn cb_page_bytes(m: &MachineKernel, cb: Cb) -> Result<u32, ttStatus> {
    m.cbs
        .get(cb)
        .map(|info| info.page_bytes)
        .ok_or(ttStatus::TT_ERROR_BUFFER_NOT_PLACED)
}

/// A tile's place inside a block: the block's base page plus `tiles` pages,
/// or, for a page index the program computes at run time, the same step added
/// into the index register the unpacker already holds. `tmp` is the compute
/// role's own scratch (the three threads have separate register files).
fn tile_page(base: u32, extra: Option<u8>, tile: u32, page_bytes: u32) -> (u32, Option<u8>) {
    // A block's pages are consecutive from the first: the tile's page is a
    // constant byte offset past it, which `SETUNPACKBASE`/`SETPACKBASE` add to
    // the cb's page pointer. The run-time page index, when there is one,
    // stays the register `page_offset` computed -- one register for the whole
    // block, never a per-tile accumulation in a register the encoder owns.
    (base + tile * page_bytes, extra)
}

/// One tile page into a `Dst` region: the unpacker's destination, its `Z`
/// plane, its element run and the page, then the request. The seed and the
/// block reload share it; tt-metal's `unpack_tile<...>` is the same sequence.
fn unpack_tile(
    m: &mut MachineKernel,
    cb: Cb,
    dtype: DType,
    elements: u32,
    page_offset: u32,
    page_extra: Option<u8>,
    reg: Dst,
) -> Result<(), ttStatus> {
    m.push(Core::Unpack, MirOp::Setdst { reg });
    m.push(
        Core::Unpack,
        MirOp::Setadczw {
            w0: None,
            w1: None,
            u0: true,
            u1: false,
            z0: Some(0),
            z1: None,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::Setadcx {
            unit: 0,
            first: 0,
            count: elements,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::UnpackConfig {
            unit: 0,
            to_src: false,
            dtype,
            haloize: false,
            add_dest_cntr: false,
            ch1_z_stride: 0,
        },
    );
    push_unpack_base(m, cb, 0, page_offset, page_extra)?;
    m.push(
        Core::Unpack,
        MirOp::Unpacr {
            unit: 0,
            count: elements,
            flip: false,
            addr_mode: 0,
        },
    );
    Ok(())
}

/// A bf16 tile into a 32-bit `Dst`: the page enters `SrcA` as bf16 and
/// `MOVA2D` widens it. tt-lang's `copy_tile` casts the same way
/// (`llk_math_eltwise_unary_sfpu_typecast` has no SFPU kernel for that pair).
fn widen_tile(
    m: &mut MachineKernel,
    cb: Cb,
    dtype: DType,
    elements: u32,
    page_offset: u32,
    page_extra: Option<u8>,
    reg: Dst,
) -> Result<(), ttStatus> {
    // The whole page at once: one `Z` plane per face, the
    // descriptor's four faces, 64 `SrcA` rows.
    m.push(
        Core::Unpack,
        MirOp::Setadczw {
            w0: None,
            w1: None,
            u0: true,
            u1: false,
            z0: Some(0),
            z1: None,
        },
    );
    m.push(
        Core::Unpack,
        MirOp::UnpackConfig {
            unit: 0,
            to_src: true,
            dtype,
            haloize: false,
            add_dest_cntr: false,
            ch1_z_stride: 0,
        },
    );
    push_unpack_base(m, cb, 0, page_offset, page_extra)?;
    m.push(
        Core::Unpack,
        MirOp::Unpacr {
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
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: false,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    // `MOVA2D` runs under address modifier 0, which names no
    // stepping: every band reads `Src` rows `8 * band` and lands
    // them in `Dst` rows `8 * band`. A stale modifier left behind
    // by an earlier op (an FPU broadcast's per-face stepping, a
    // matmul's K walk) would advance the `Src`/`Dst` counters on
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
    // 32-bit `Dst` holds a tile's 1024 elements in 64 rows.
    for band in 0..(DST_ROWS / 8) {
        m.push(
            Core::Math,
            MirOp::Mova2d {
                use_dst32b_lo: false,
                src_row: 8 * band,
                addr_mod: 0,
                move8_rows: true,
                reg,
                at: 8 * band,
            },
        );
    }
    // `SETRWC(CLR_A)`: the `SrcA` bank goes back to the
    // unpacker now that the Matrix Unit has read it.
    m.push(
        Core::Math,
        MirOp::Setrwc {
            src_a: 0,
            src_b: 0,
            dst: 0,
            flip_src_a: true,
            flip_src_b: false,
            dst_cr: false,
        },
    );
    Ok(())
}

/// The stripped block's channel-major layout is a permutation of its pages for
/// every channel count, not just the full part's eight. A count of five is
/// neither this card's seven nor the architecture's maximum, so a bank count
/// baked back into the composition fails here.
#[test]
fn a_strip_layout_is_a_permutation_for_any_channel_count() {
    for banks in [1u32, 2, 3, 5, 7, 8, 9] {
        for pages in [2u32, 4, 8, 9, 16, 23] {
            let layout = StripLayout {
                pages,
                per_channel: pages / banks,
                banks,
            };
            let mut seen = vec![false; pages as usize];
            for page in 0..pages {
                let channel = page % banks;
                let stripe = page / banks;
                let slot = strip_slot(&layout, page);
                assert_eq!(
                    slot,
                    layout.base(channel) + stripe,
                    "{pages} pages over {banks} channels: page {page} slot"
                );
                assert!(slot < pages, "{pages}/{banks}: page {page} slot {slot}");
                assert!(
                    !seen[slot as usize],
                    "{pages} pages over {banks} channels: slot {slot} named twice"
                );
                seen[slot as usize] = true;
                assert!(
                    stripe < layout.pages_on(channel),
                    "{pages}/{banks}: page {page} past channel {channel}'s pages"
                );
            }
            let mut next = 0;
            let mut total = 0;
            for channel in 0..banks {
                assert_eq!(layout.base(channel), next, "{pages}/{banks}: base");
                next += layout.pages_on(channel);
                total += layout.pages_on(channel);
            }
            assert_eq!(total, pages, "{pages} pages over {banks} channels");
        }
    }
}
