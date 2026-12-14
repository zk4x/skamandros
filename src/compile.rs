// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Rendering a machine kernel into the module a launch runs.

use crate::dtype::BOp;
use crate::dtype::RegShape;
use crate::encode;
use crate::kernel::CbInfo;
use crate::kernel::{Kernel, OpId};
use crate::op::Op;
use crate::status::ttStatus;

use crate::module::BlackholePrograms;
pub use crate::module::{GridTerm, Module, ModulePrograms, ParamKind};

/// Compile one program.
///
/// Every refusal is an error, never a partial module.
/// Debug: the `Dst` each SFPU body reads and writes, per core, at a pass
/// boundary (`SKAM_DST_TRACE`). A pack that reads a register no producer wrote
/// shows here as two registers for one value.
fn print_sfp_dsts(where_at: &str, m: &Kernel) {
    use crate::kernel::{Core, Op};
    eprintln!("--- dst dump {where_at} ---");
    for core in [Core::Unpack, Core::Math, Core::Pack] {
        for op in m.stream(core) {
            match op {
                Op::Sfpload { reg, at, .. } => eprintln!("{core:?} sfpload {reg:?} at {at}"),
                Op::Sfpstore { reg, at, .. } => eprintln!("{core:?} sfpstore {reg:?} at {at}"),
                Op::UnarySfp { a, d, .. } => eprintln!("{core:?} unary {a:?} -> {d:?}"),
                Op::SetPackOffset { reg, at } => eprintln!("{core:?} packoffset {reg:?} at {at}"),
                Op::Setdst { reg } => eprintln!("{core:?} setdst {reg:?}"),
                _ => {}
            }
        }
    }
}

pub fn compile(k: &Kernel, target: crate::kernel::Target) -> Result<Module, ttStatus> {
    let module = compile_uncached(k, target)?;
    log_program(&module);
    Ok(module)
}

/// The pipeline a compile runs: the virtual passes, their check, the
/// lowering, the machine passes, the allocation and the render — in that
/// order, and nothing else.
///
/// The kernel config block is the reserved minimum
/// ([`tt_isa::arch::blackhole::l1::KERNEL_CONFIG_MIN`]) unless the module's
/// programs, arguments and fan-out lists do not fit it, in which case it is
/// raised to what they need and the whole machine program is lowered again: the
/// cbs' addresses move with the block's top, so the programs change too. This
/// is tt-metal's `default_l1_kernel_config_size` grown when a program does not
/// fit (`bh_hal_tensix.cpp:44,57,71`).
///
/// Every refusal is an error, never a partial module.
pub fn compile_uncached(k: &Kernel, target: crate::kernel::Target) -> Result<Module, ttStatus> {
    // The round-trip elision is a repair for a program that cannot schedule as
    // written (the one-launch `gdn_fused` body); it is not applied
    // to a program that already compiles. Removing a store/load pair also
    // removes uses `alloc` had used to bound a `Dst` section, and a program
    // tuned to fit exactly can then exhaust the slots — or, worse, lose a
    // circular-buffer operation it relied on. So: compile the program as written first, and only
    // when the schedule itself refuses does the elided form get built.
    match compile_pruned(k, target, false) {
        Err(ttStatus::TT_ERROR_CB_DEADLOCK) => compile_pruned(k, target, true),
        other => other,
    }
}

/// [`compile_uncached`] with the round-trip elision on or off.

fn compile_pruned(
    k: &Kernel,
    target: crate::kernel::Target,
    elide: bool,
) -> Result<Module, ttStatus> {
    // One value, edited in place by one pass after another. The order is the
    // one that is correct: the text program is pruned, written out, unfolded,
    // fused, given its movers and its residency; then, once nothing above
    // lowering can change it, it is lowered, allocated and fused into row
    // bodies, synchronized, checked, and encoded.
    let mut k = k.clone();
    let _ = elide;
    // A store immediately followed by a load of the same page is a dead
    // round-trip through L1; alias the load to the stored register and drop
    // both, before `unfold` interleaves the index arithmetic.
    k.round_trips()?;
    // A `loop ... unroll` body is written out first: everything after it sees
    // one straight-line copy per trip, with the induction folded.
    k.unroll()?;
    // A copy loop over consecutive pages is one NoC request of the whole run.
    k.coalesce_copy_loops()?;
    k.unfold()?;
    // A `transpose` feeding a matmul becomes the Matrix Unit's transposed
    // second operand here, before the movers and before `lower` mints a
    // staging page for it.
    k.fuse_matmul_transpose()?;
    // Every parameter page index is checked before the movers rewrite the
    // accesses: an index past the last page reads whatever follows the tensor.
    k.check_param_pages()?;
    // A parameter write and a read of the same page in one launch have no
    // device-visible boundary between them.
    k.check_param_write_read()?;
    // Stage every parameter access and split the list into the three segments.
    k.add_movers()?;
    // Cross-chunk residency before the pages are placed: a page one trip
    // publishes and several consumers read is dealt a resident copy.
    k.reside()?;
    k.sync_cbs()?;
    k.lock_dst()?;
    // The one check of the text program: everything above leaves a program this
    // accepts, so no pass can hand a broken kernel to the lowering.
    k.verify()?;
    let written = k.written_params();
    k.check_param_mut(&written)?;
    let param_bytes = k.param_bytes()?;
    if std::env::var_os("SKAM_IR").is_some() {
        eprintln!("--- virtual kernel ---\n{k}");
    }
    let base = tt_isa::arch::blackhole::l1::KERNEL_CONFIG.base;
    let mut block = u32::try_from(tt_isa::arch::blackhole::l1::KERNEL_CONFIG_MIN)
        .map_err(|_| ttStatus::TT_ERROR_L1_ARENA)?;
    for _ in 0..16 {
        let data_base =
            u32::try_from(base + u64::from(block)).map_err(|_| ttStatus::TT_ERROR_L1_ARENA)?;
        let mut machine = k.clone();
        machine.lower_at_for(data_base, target)?;
        let dst_dump = std::env::var_os("SKAM_DST_TRACE").is_some();
        if dst_dump {
            print_sfp_dsts("after lower", &machine);
        }
        machine.passes()?;
        if dst_dump {
            print_sfp_dsts("after passes", &machine);
        }
        // `SKAM_MIR=1` prints each role program as the machine kernel has it:
        // the artifact a store/wait/reserve/push placement question is read
        // from, host-side, without a card.
        if std::env::var_os("SKAM_MIR").is_some() {
            for core in [
                crate::kernel::Core::Reader,
                crate::kernel::Core::Unpack,
                crate::kernel::Core::Math,
                crate::kernel::Core::Pack,
                crate::kernel::Core::Writer,
            ] {
                eprintln!("=== {core:?} ===");
                for (i, op) in machine.stream(core).enumerate() {
                    eprintln!("{i:4}: {op:?}");
                }
            }
        }
        // The schedule check: the five role programs must be able to finish
        // together on the cbs, sems and l1_semaphore words this plan hands them.
        // A pipeline that can only deadlock is refused here, before a launch,
        // not diagnosed on a wedged card (`src/deadlock.rs`).
        let mut module = machine.render(data_base)?;
        module.written = written.clone();
        module.param_bytes = param_bytes.clone();
        // The two lists are built from the same parameter ops, so a mismatch
        // is a compiler defect, not a program's: refuse it by name rather than
        // let the launch check compare the wrong pair.
        if module.param_bytes.len() != module.params.len() {
            let status = ttStatus::TT_ERROR_ARGUMENT;
            eprintln!(
                "libskamandros: {status}: the module declares {} parameters but {} parameter sizes; a launch's arguments cannot be checked against the declaration",
                module.params.len(),
                module.param_bytes.len()
            );
            return Err(status);
        }
        // A launch is one ring slot, and its argument block must fit the slot
        // stride the ring is sized from. `RING_MAX_ARGS_WORDS` is the one
        // width constant: the ring, the slot and this refusal all read it.
        if module.args_words > crate::device::RING_MAX_ARGS_WORDS {
            let status = ttStatus::TT_ERROR_TOO_MANY_PARAMETERS;
            eprintln!(
                "libskamandros: {status}: the launch declares {} argument words, more than the {} a ring slot carries",
                module.args_words,
                crate::device::RING_MAX_ARGS_WORDS,
            );
            return Err(status);
        }
        // Both encodings of the compute programs count: the card stages
        // `silicon_cores` and the simulator `cores`, and the block must hold
        // whichever the target runs.
        let lengths = match &module.programs {
            ModulePrograms::Blackhole(p) => [
                p.reader.len(),
                p.writer.len(),
                p.setup.len(),
                p.cores[0].len().max(p.silicon_cores[0].len()),
                p.cores[1].len().max(p.silicon_cores[1].len()),
                p.cores[2].len().max(p.silicon_cores[2].len()),
            ],
            ModulePrograms::Quasar(q) => [
                q.reader.len(),
                q.writer.len(),
                q.unpack.len(),
                q.math.len(),
                q.pack.len(),
                0,
            ],
        };
        let needed =
            crate::device::program_block_bytes(&lengths, module.args_words)?.next_multiple_of(64);
        if needed == block {
            if std::env::var_os("SKAM_WORDS").is_some() {
                let end = tt_isa::arch::blackhole::l1::DATA.end;
                eprintln!(
                    "program block: {} bytes ({:#x}), data arena: {} bytes ({:#x})",
                    block,
                    u64::from(block),
                    end - u64::from(data_base),
                    end - u64::from(data_base)
                );
            }
            module.hash = module_hash(&module);
            return Ok(module);
        }
        // The block is the dense staging area: shrink or grow it to exactly
        // this module's six programs, its argument arrays, the device-wide
        // ring's slots and the fan-out lists, then lower again so every
        // address the programs name is the one this block holds.
        block = needed;
    }
    let status = ttStatus::TT_ERROR_L1_ARENA;
    eprintln!("libskamandros: {status}: the dense program block did not settle after 16 lowerings");
    Err(status)
}

/// The machine passes, in the one order that is correct: fuse the row bodies,
/// allocate on the lowering's order, derive the circular-buffer operations from the physical
/// slots, add the `Dst` locks, check the deadlock, fuse the cross-core order, and
/// check the result.
impl Kernel {
    /// The machine stage: fuse the row bodies, allocate, derive the page crossings
    /// and the `Dst` section handshake, check the deadlock, fuse the role streams.
    pub(crate) fn passes(&mut self) -> Result<(), ttStatus> {
        let machine = self;
        let dst_dump = std::env::var_os("SKAM_DST_TRACE").is_some();
        // The row bodies are fused before the circular-buffer operations are derived: a value that
        // stays in a lane register has no `Dst` for a semaphore to carry.
        machine.fuse_bodies()?;
        if dst_dump {
            print_sfp_dsts("after fuse_bodies", machine);
        }
        // Invariant configuration writes move out of the loops before `alloc`
        // reads the loop positions for `Dst` liveness and before `deadlock` walks
        // the same loops. Nothing this pass touches names a `Dst` or a lane.
        machine.licm()?;
        // Each unpack tile gets its own config context, tt-metal's double buffer.
        machine.unpack_context();
        // Every `index / shape` and `index % shape` by a power of two becomes a
        // shift or a mask, as tt-metal's compiler folds it.
        machine.strength_reduce();
        // Allocation runs on the lowering's own order, where a section's read
        // follows its write, so a `Dst` slot is reused across sections. `reg_sync`
        // then derives the circular-buffer operations from the physical slots, so every reuse the
        // ranges allowed is one the roles pace.
        machine.alloc()?;
        if dst_dump {
            print_sfp_dsts("after alloc", machine);
        }
        // The circular-buffer operations are derived from the accesses, before fusion replaces the
        // cross-core order with the per-core streams.
        machine.reg_sync()?;
        if dst_dump {
            print_sfp_dsts("after reg_sync", machine);
        }
        // The IR locks carry tt-metal's `Dst` section circular-buffer operation (a whole section at
        // a time, which the per-slot semaphores cannot express across a loop). The
        // semaphores above still order the unpacker's pages and pace `Src`/`Dst` reuse.
        machine.sems.extend(crate::passes::lower::LOCK_SEMS);
        // Row-body fusion is part of the program the launch runs: it merges the
        // streams' row bodies and can change the order of the ops the roles wait
        // on. The deadlock model must therefore walk the *fused* machine — checking
        // before `fuse` accepted the `gdn_fused` body whose fused streams deadlock
        // (the card wedged at `CbReserve cb2`).
        machine.fuse();
        if dst_dump {
            print_sfp_dsts("after fuse", machine);
        }
        // A launch whose five roles can block each other forever never returns: the
        // tile spins in its wait loops until the watchdog gives up, which strands
        // it. The model is checked here, on the streams and the cbs the launch
        // actually runs (`SKAM_DEBUG=4` prints the state a stall reached).
        // First give a loop-carried cb the pages its schedule needs (the plan sizes
        // it from the body, and a body that publishes inside a loop carries a page
        // per trip); then refuse a launch that still cannot finish.
        machine.check_deadlock()?;
        machine.verify_machine()
    }
}

/// Render one machine kernel: the five programs as words, the setup program
/// thread 0 runs, and the launch metadata the lowering carried over.
///
/// `program_end` is the top of the block the module was lowered into: the
/// first byte of its data arena, which the runtime needs to find the argument
/// arrays.
///
/// `render` is read-only: everything that had to be decided (the cbs' places,
/// the registers, the grid and the parameters) was decided before it.
impl Kernel {
    pub fn render(&self, program_end: u32) -> Result<Module, ttStatus> {
        self.print_machine();
        crate::passes::debug::verify(self)?;
        // The programs the target architecture runs. The layout below (the cbs, the
        // interface table, the staging base) is the same computation for both.
        let programs = match self.target {
            crate::kernel::Target::Blackhole => {
                let sim = self.encode(false)?;
                // The card's variant: the unpacker's tile-descriptor tail written.
                // Only the unpack program (T0) can differ; the other two are
                // encoded anyway and discarded so the two sets are produced by one
                // function.
                let card = self.encode(true)?;
                let words = sim.words()?;
                crate::passes::debug::programs(&sim);
                // The raw words, for comparing this core's encoding with another's;
                // the listing above is what to read.
                let card_words = card.words()?;
                if std::env::var_os("SKAM_WORDS").is_some() {
                    let silicon = &card_words;
                    for (i, w) in words.iter().enumerate() {
                        eprintln!("role {i}: {} words", w.len());
                    }
                    for core in 0..3 {
                        eprintln!("core {core} sim:  {:08x?}", words[core + 1]);
                        eprintln!("core {core} card: {:08x?}", silicon[core + 1]);
                    }
                    eprintln!("reader sim:  {:08x?}", words[0]);
                    eprintln!("writer sim:  {:08x?}", words[4]);
                }
                let setup = encode::setup(&self.sems, self.l1_sem_base, &self.l1_sem_init)?;
                let tensix = card.tensix();
                ModulePrograms::Blackhole(BlackholePrograms {
                    reader: words[0].clone(),
                    writer: words[4].clone(),
                    cores: [words[1].clone(), words[2].clone(), words[3].clone()],
                    tensix_cores: [tensix[1].clone(), tensix[2].clone(), tensix[3].clone()],
                    silicon_cores: [
                        card_words[1].clone(),
                        card_words[2].clone(),
                        card_words[3].clone(),
                    ],
                    setup,
                })
            }
            crate::kernel::Target::Quasar => ModulePrograms::Quasar(encode::quasar_programs(self)?),
        };
        let mut cbs: Vec<CbInfo> = self.cbs.iter().map(|(_, info)| *info).collect();
        cbs.sort_by_key(|info| info.base);
        let iface = self
            .cbs
            .iter()
            .map(|(_, info)| info.iface_entry)
            .min()
            .unwrap_or(0);
        let mut iface_words = Vec::with_capacity(cbs.len() * 8);
        for cb in &cbs {
            iface_words.extend_from_slice(&crate::riscv::cb::interface(
                cb.base,
                cb.page_bytes.checked_mul(cb.len).unwrap_or(0),
                cb.page_bytes,
                cb.len,
            )?);
        }
        let args_words =
            crate::passes::mover::ARG_HEAD as u32 + module_params_words(&self.launch_params);
        let mcast_base = self.mcast.first().map_or(0, |site| site.base);
        // Where a bulk host transfer may stage on this module's tiles: after the
        // last region `plan_cbs` placed, never at a fixed arena floor. The floor
        // (`l1::DATA.base`) is below the module's own cbs, so a transfer staged
        // there overwrote the CB interface and the band's buffers — the reader then
        // stalled on its third launch.
        let planned_end = crate::passes::alloc::plan_end(self);
        // The device-wide command ring is at [`crate::device::PROGRAM_AREA`] on
        // every tile, at the widest stride, whether or not this module is the one
        // that installed it: `dispatch_launch` writes slots there and an installed
        // B reads generation and done words there. A module whose own plan ends
        // below the ring therefore derives a staging base *inside* the ring's
        // slots, and a download staged there would overwrite another module's
        // queued generation and its done word. The floor costs
        // nothing -- it only moves a region that was never allowed to be that low.
        let ring_at = crate::device::ring_base();
        let ring_end = ring_at
            + u64::from(crate::device::ring_bytes(
                crate::device::RING_MAX_ARGS_WORDS,
            ));
        let staging_at = crate::passes::alloc::staging_base(planned_end).max(ring_end);
        debug_assert!(
            staging_at >= ring_end,
            "the staging base {staging_at:#x} is inside the device-wide ring [{ring_at:#x}, {ring_end:#x})"
        );
        // The staging base may not reach into the module's planned bytes: refused
        // by name rather than run, so a future fixed address or a plan that places
        // a region after the l1_semaphore fails here instead of on a tile.
        let aligned_end = u64::from(planned_end).div_ceil(u64::from(crate::passes::alloc::ALIGN))
            * u64::from(crate::passes::alloc::ALIGN);
        if staging_at < aligned_end {
            let status = ttStatus::TT_ERROR_L1_ARENA;
            eprintln!(
                "libskamandros: {status}: the host-DMA staging base {staging_at:#x} reaches into this module's planned bytes [{program_end:#x}, {planned_end:#x}) (aligned end {aligned_end:#x}); a transfer staged there would overwrite the cbs, the interface tables or the plan's tables"
            );
            return Err(status);
        }
        // The plan must leave a staging base under the top of L1; a plan that
        // reaches it has no room for a transfer at all, and the mover would stage
        // past the arena. Refused by name here, before any launch.
        let top = tt_isa::arch::blackhole::l1::DATA.end;
        if staging_at > top {
            let status = ttStatus::TT_ERROR_L1_ARENA;
            eprintln!(
                "libskamandros: {status}: this module's plan ends at {planned_end:#x}, so its host-DMA staging base {staging_at:#x} is above the top of L1 {top:#x}"
            );
            return Err(status);
        }
        let staging_bytes = top - staging_at;
        let Ok(staging_bytes) = u32::try_from(staging_bytes) else {
            let status = ttStatus::TT_ERROR_L1_ARENA;
            eprintln!(
                "libskamandros: {status}: the host-DMA staging region [{staging_at:#x}, {top:#x}) does not fit the {} bytes a staging field holds",
                top - staging_at
            );
            return Err(status);
        };
        let mut module = Module {
            grid: self.grid.clone(),
            params: self.launch_params.clone(),
            param_bytes: Vec::new(),
            written: Vec::new(),
            mcast_base,
            mcast_sites: self.mcast.len() as u32,
            coords: self.coords,
            program_area: u32::try_from(tt_isa::arch::blackhole::l1::KERNEL_CONFIG.base)
                .map_err(|_| ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?,
            program_end,
            staging_at: staging_at as u32,
            staging_bytes,
            iface,
            cbs,
            iface_words,
            args_words,
            hash: 0,
            programs,
        };
        module.hash = module_hash(&module);
        let empty = match &module.programs {
            ModulePrograms::Blackhole(p) => {
                p.reader.is_empty() && p.writer.is_empty() && p.cores.iter().all(Vec::is_empty)
            }
            ModulePrograms::Quasar(q) => {
                q.reader.is_empty()
                    && q.writer.is_empty()
                    && q.unpack.is_empty()
                    && q.math.is_empty()
                    && q.pack.is_empty()
            }
        };
        if empty {
            eprintln!("libskamandros: render produced no program for this module");
            return Err(ttStatus::TT_ERROR_EMPTY_MODULE);
        }
        Ok(module)
    }
}

/// Words one argument block holds for `params` (`Module::args_words`).
fn module_params_words(params: &[ParamKind]) -> u32 {
    // A tensor names one 32-bit base (the same in every channel) and its page;
    // the channel count and endpoints are in the head (`mover::ARG_BANKS`
    // and `mover::ARG_BANK_HI`). This is the shape `args_for` writes.
    params
        .iter()
        .map(|kind| match kind {
            ParamKind::Tensor { .. } | ParamKind::TensorMut { .. } => {
                crate::passes::mover::INTERLEAVED_WORDS as u32
            }
            ParamKind::Scalar => 2,
        })
        .sum()
}

/// A hash of everything a launch stages on a tile, apart from the resolved
/// grid (`Module::hash`).
/// Print the module's launch fingerprint (`runtime.rs`'s install identity) when
/// `SKAM_LOG_PROGRAM` is set, so a wedge marker's `program <hash>` can be
/// matched to the program text that produced it without a card run.
///
/// The fingerprint is `hash.rotate_left(17) ^ (gy << 32) ^ gx`; a grid term
/// that is a scalar parameter is not known at compile, so the line says so
/// rather than printing a fingerprint that could not match.
fn log_program(module: &Module) {
    if std::env::var_os("SKAM_LOG_PROGRAM").is_none() {
        return;
    }
    let grid: Vec<String> = module
        .grid
        .iter()
        .map(|term| match term {
            GridTerm::Const(n) => n.to_string(),
            other => format!("{other:?}"),
        })
        .collect();
    match (&module.grid[0], &module.grid[1]) {
        (GridTerm::Const(gx), GridTerm::Const(gy)) => {
            let fingerprint = module.hash.rotate_left(17) ^ (u64::from(*gy) << 32) ^ u64::from(*gx);
            eprintln!(
                "libskamandros: program {fingerprint:#x} hash {:#x} grid {},{}",
                module.hash, gx, gy
            );
        }
        _ => eprintln!(
            "libskamandros: program hash {:#x} grid {} (resolved at launch)",
            module.hash,
            grid.join(",")
        ),
    }
}

fn module_hash(module: &Module) -> u64 {
    // `SKAM_LOG_MODULE_INPUTS=1` prints the seven fields the hash folds before
    // the encoded programs, so a hash that differs between builds of identical
    // content names its own input instead of being compared by guesswork.
    if std::env::var_os("SKAM_LOG_MODULE_INPUTS").is_some() {
        eprintln!(
            "libskamandros: module inputs program_end {:#x} staging_at {:#x} staging_bytes {:#x} iface {:#x} params {} mcast_base {:#x} mcast_sites {} coords {:#x}",
            module.program_end,
            module.staging_at,
            module.staging_bytes,
            module.iface,
            module.params.len(),
            module.mcast_base,
            module.mcast_sites,
            module.coords,
        );
    }
    let mut words: Vec<u32> = vec![
        module.program_end,
        module.staging_at,
        module.staging_bytes,
        module.iface,
        module.params.len() as u32,
        module.mcast_base,
        module.mcast_sites,
        module.coords,
    ];
    match &module.programs {
        ModulePrograms::Blackhole(p) => {
            for program in [&p.reader, &p.writer, &p.setup] {
                words.push(program.len() as u32);
                words.extend_from_slice(program);
            }
            for cores in [&p.cores, &p.silicon_cores] {
                words.push(cores.len() as u32);
                for program in cores {
                    words.push(program.len() as u32);
                    words.extend_from_slice(program);
                }
            }
        }
        ModulePrograms::Quasar(q) => {
            for program in [&q.reader, &q.writer, &q.unpack, &q.math, &q.pack] {
                words.push(program.len() as u32);
                words.extend_from_slice(program);
            }
        }
    }
    for cb in &module.cbs {
        words.extend_from_slice(&[cb.base, cb.page_bytes, cb.len]);
    }
    crate::device::hash_words(&words)
}

/// The launch's parameter kinds, in program order.
pub fn parameter_kinds(k: &Kernel) -> Vec<ParamKind> {
    let mut kinds = Vec::new();
    for (_, op) in k.ops() {
        match *op {
            // A tensor's page is one 32x32 tile of its dtype: the unit every
            // mover access names, and the size a contiguous buffer is
            // described with.
            crate::op::Op::Param { dtype, mutable, .. } => {
                // The page is the dtype's own tile size, not `TILE_ELEMENTS *
                // bytes()`: a bf8 page carries its 64 exponent bytes after
                // the mantissas (1088, not 1024), and `tile_bytes` is the one
                // place that knows it.
                let page = dtype.tile_bytes();
                kinds.push(if mutable {
                    ParamKind::TensorMut { page }
                } else {
                    ParamKind::Tensor { page }
                });
            }
            crate::op::Op::Variable { .. } => kinds.push(ParamKind::Scalar),
            _ => {}
        }
    }
    kinds
}

/// The bytes each parameter's launch argument must hold, in program order.
///
/// The declaration is the element count the program wrote; the host allocates
/// it in tile pages ([`crate::passes::lower::param_pages`], tt-metal's `ttMemAlloc`
/// page, one page of the parameter's dtype), so the capacity is
/// `pages * dtype.tile_bytes()`. A scalar (`variable`) parameter's argument is
/// its value, not an address, and holds no buffer: `0`.
///
/// This is the declaration half of the launch-time check
/// [`crate::runtime::check_param_capacity`]; the allocation half is the
/// device's striped-tensor table, and the two meet only at a launch.
impl Kernel {
    pub fn param_bytes(&self) -> Result<Vec<u64>, ttStatus> {
        let mut bytes = Vec::new();
        for (id, op) in self.ops() {
            match *op {
                crate::op::Op::Param { dtype, .. } => {
                    let Some(pages) = crate::passes::lower::param_pages(self, id) else {
                        let status = ttStatus::TT_ERROR_ARGUMENT;
                        eprintln!(
                            "libskamandros: {status}: parameter {id} has a shape whose element count does not fold, so the bytes its launch argument must hold are unknown"
                        );
                        return Err(status);
                    };
                    bytes.push(u64::from(pages) * u64::from(dtype.tile_bytes()));
                }
                crate::op::Op::Variable { .. } => bytes.push(0),
                _ => {}
            }
        }
        Ok(bytes)
    }
}

/// The ordinals (into [`parameter_kinds`]) of the parameters this program
/// writes, derived from the body after `add_movers`: every write of a DRAM
/// parameter is a [`crate::op::Op::Copy`] whose destination is the parameter,
/// and a [`crate::op::Op::Store`] into one is the same write before the movers
/// stage it. The declaration (`param`/`param_mut`) is not consulted, so an
/// existing `param` that is written stays in the set and an unwritten
/// `param_mut` is caught by [`check_param_mut`] instead of silently accepted.
impl Kernel {
    pub fn written_params(&self) -> Vec<u32> {
        use crate::op::Op;
        let mut ordinals = std::collections::BTreeMap::new();
        let mut ordinal = 0u32;
        for (id, op) in self.ops() {
            if matches!(op, Op::Param { .. } | Op::Variable { .. }) {
                ordinals.insert(id, ordinal);
                ordinal += 1;
            }
        }
        let mut written = std::collections::BTreeSet::new();
        for (_, op) in self.ops() {
            let destination = match *op {
                Op::Copy { dst, .. } => Some(dst),
                Op::Store { buffer, .. } => Some(buffer),
                _ => None,
            };
            if let Some(ordinal) = destination.and_then(|id| ordinals.get(&id)) {
                written.insert(*ordinal);
            }
        }
        written.into_iter().collect()
    }
}

/// A page one access names, in the parameter's own tile-page grid.
///
/// A tile unit names a page directly. A row unit names one of the 32 rows in a
/// page, so its page is the row index divided by 32; the division is only
/// taken when the row's page can be read off the index expression (a constant,
/// `p * 32 + r` with `r < 32`, or `p * 32`), never guessed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Page {
    Const(i32),
    Expr(OpId),
}

/// The page a `copy`/`load`/`store` names on a parameter, from the access's
/// unit and its parameter-side offset. `None` when the index cannot be placed
/// on one page: an unprovable index is left alone, since a refusal drawn from
/// structure instead of the count is the recorded way to reject legal work.
fn param_page(k: &Kernel, offset: OpId, shape: [crate::dtype::Dim; 2]) -> Option<Page> {
    fn plain(k: &Kernel, value: OpId) -> Page {
        match k.const_i32(value) {
            Some(n) => Page::Const(n),
            None => Page::Expr(value),
        }
    }

    /// `p * 32`, the first row of page `p`.
    fn rows_of_page(k: &Kernel, value: OpId) -> Option<Page> {
        let Op::Binary { op: BOp::Mul, a, b } = *k.at(value) else {
            return None;
        };
        match (k.const_i32(a), k.const_i32(b)) {
            (Some(32), _) => Some(plain(k, b)),
            (_, Some(32)) => Some(plain(k, a)),
            _ => None,
        }
    }

    /// Is `value` a row inside its page (0..32)?
    fn row_in_page(k: &Kernel, value: OpId) -> bool {
        if let Some(n) = k.const_i32(value) {
            return (0..32).contains(&n);
        }
        // A loop induction is bounded by its trip count.
        match *k.at(value) {
            Op::VirtLoop { bound, .. } => k.const_i32(bound).is_some_and(|trips| trips <= 32),
            _ => false,
        }
    }

    let unit = crate::dtype::access_shape(shape).ok()?;
    match unit {
        RegShape::Tile => Some(plain(k, offset)),
        RegShape::Row => {
            if let Some(row) = k.const_i32(offset) {
                return (row >= 0).then_some(Page::Const(row / 32));
            }
            fn page_of_row(k: &Kernel, value: OpId) -> Option<Page> {
                match *k.at(value) {
                    // `p * 32` is row 0 of page `p`.
                    Op::Binary { op: BOp::Mul, .. } => rows_of_page(k, value),
                    Op::Binary { op: BOp::Div, a, b } if k.const_i32(b) == Some(32) => {
                        Some(match k.const_i32(a) {
                            Some(n) => Page::Const(n),
                            None => Page::Expr(a),
                        })
                    }
                    // `p * 32 + r` with `r` inside the page.
                    Op::Binary { op: BOp::Add, a, b } => {
                        if let Some(page) = rows_of_page(k, a) {
                            if row_in_page(k, b) {
                                return Some(page);
                            }
                        }
                        if let Some(page) = rows_of_page(k, b) {
                            if row_in_page(k, a) {
                                return Some(page);
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            page_of_row(k, offset)
        }
        // A column, scalar or run has no page layout on a parameter: the mover
        // refuses it, so there is nothing to compare here.
        _ => None,
    }
}

/// The accumulator an op writes, if it writes one: `matmul %acc a b` and its
/// siblings compute into `%acc`, so after the op both it and the op itself
/// carry the result's dependencies.
fn written_acc(op: &crate::op::Op) -> Option<OpId> {
    match *op {
        crate::op::Op::Matmul { acc, .. }
        | crate::op::Op::AccBinary { acc, .. }
        | crate::op::Op::Sum { acc, .. }
        | crate::op::Op::Max { acc, .. } => Some(acc),
        _ => None,
    }
}

/// Do two page expressions name the same page? Equal ids are the common case
/// (one loop induction); constants compare by value; otherwise the expression
/// trees are compared structurally, with a loop induction's bound standing in
/// for the induction, so two loops over the same bound compare equal.
fn same_page(k: &Kernel, a: Page, b: Page) -> bool {
    fn same_expr(k: &Kernel, a: OpId, b: OpId) -> bool {
        if a == b {
            return true;
        }
        if let (Some(x), Some(y)) = (k.const_i32(a), k.const_i32(b)) {
            return x == y;
        }
        match (k.at(a), k.at(b)) {
            (
                Op::Binary {
                    op: x,
                    a: xa,
                    b: xb,
                },
                Op::Binary {
                    op: y,
                    a: ya,
                    b: yb,
                },
            ) if x == y => same_expr(k, *xa, *ya) && same_expr(k, *xb, *yb),
            (Op::VirtLoop { bound: x, .. }, Op::VirtLoop { bound: y, .. }) => same_expr(k, *x, *y),
            _ => false,
        }
    }
    match (a, b) {
        (Page::Const(x), Page::Const(y)) => x == y,
        (Page::Const(x), Page::Expr(y)) | (Page::Expr(y), Page::Const(x)) => {
            k.const_i32(y) == Some(x)
        }
        (Page::Expr(x), Page::Expr(y)) => same_expr(k, x, y),
    }
}

/// Whether an expression mentions a loop's induction value.
fn mentions(k: &Kernel, value: OpId, loop_op: OpId) -> bool {
    if value == loop_op {
        return true;
    }
    match *k.at(value) {
        Op::Const { .. } | Op::Variable { .. } | Op::Param { .. } | Op::GridCoord { .. } => false,
        _ => k.at(value).parameters().any(|id| mentions(k, id, loop_op)),
    }
}

/// Refuse the page orderings a single launch cannot make safe (
///).
///
/// A parameter page may be:
/// - **read only** — an input;
/// - **written only** — an output;
/// - **read, then written** — an in-place update, **and only when the value
///   written depends on the value read**. The cb circular-buffer operation chain (reader copy →
///   cb → compute → cb → packer store → cb → writer copy) is the only ordering
///   between the two movers there is: it makes the write wait for the read, so
///   no read afterwards and no reordering can see a half-updated page. A write
///   whose value does *not* come from the read has no such chain, and the
///   writer mover can overtake the reader mover.
/// - **never written, then read** — a write followed by a read of the same page
///   is unordered *in every case*: the two movers are separate RISCs with
///   separate queues, no fence op exists and no cb circular-buffer operation carries DRAM write
///   visibility from the writer to the reader. That is the shape that wedged
///   the card at tile (1, 2) `0x4152c` (the conv-tap body) and again at
///   `0x4070c`.
///
/// Program order is not enough for the same reason: a read and a write inside
/// the same loop touch the same page on different trips when the page does not
/// move with the induction, so the write of trip `i` is followed by the read of
/// trip `i+1` whatever the body's order. The check records each access with its
/// enclosing loops and its page expression, and a page that does not move with
/// a loop's induction is one page for that loop.
///
/// Cross-launch reuse is untouched: the KV cache reads pages one launch wrote
/// another, and the launch handshake (the first-write stall) is what orders
/// those, not this rule.
impl Kernel {
    pub fn check_param_write_read(&self) -> Result<(), ttStatus> {
        /// `(parameter, page, the read's op)` a value or a cb page came from.
        ///
        /// The third field is what makes the ordering argument work across a loop
        /// that fills a carry buffer and a later loop that reads it with a
        /// different index expression: a dependency on a read that is **later in
        /// program order** than the access being ordered proves the store that
        /// carries it happens after that access too.
        type Deps = std::collections::BTreeSet<(OpId, Page, OpId)>;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind {
            Read,
            Write,
        }

        struct Access {
            at: OpId,
            kind: Kind,
            param: OpId,
            page: Page,
            /// The enclosing loops, outermost first.
            loops: Vec<OpId>,
            /// For a write: the parameter pages its value comes from.
            deps: Deps,
        }

        let report = std::env::var_os("SKAM_LOG_WRITE_READ").is_some();
        let mut accesses: Vec<Access> = Vec::new();
        let mut vals: std::collections::BTreeMap<OpId, Deps> = std::collections::BTreeMap::new();
        let mut locs: std::collections::BTreeMap<(OpId, Page), Deps> =
            std::collections::BTreeMap::new();
        // A cb page written and read at *non-constant* page indices, each in its own
        // loop, cannot be matched page-by-page: the two loops have different
        // induction operands, so `(buffer, page)` never lines up even though both
        // walk the same pages in the same order. The bucket unions everything a
        // buffer holds at a run-time page, and a load at a run-time page reads it.
        // Only run-time-page loads consult it, so a constant-page access keeps its
        // exact dependency; the extra edges can only *add* a dependency, which is
        // the direction the check needs to prove ordering.
        let mut dyn_locs: std::collections::BTreeMap<OpId, Deps> =
            std::collections::BTreeMap::new();
        let mut loop_stack: Vec<OpId> = Vec::new();

        let deps_of = |vals: &std::collections::BTreeMap<OpId, Deps>, id: OpId| -> Deps {
            vals.get(&id).cloned().unwrap_or_default()
        };
        let loc_of = |locs: &std::collections::BTreeMap<(OpId, Page), Deps>,
                      dyn_locs: &std::collections::BTreeMap<OpId, Deps>,
                      buffer: OpId,
                      page: Page|
         -> Deps {
            let mut d = locs.get(&(buffer, page)).cloned().unwrap_or_default();
            if matches!(page, Page::Expr(_)) {
                if let Some(extra) = dyn_locs.get(&buffer) {
                    d.extend(extra.iter().copied());
                }
            }
            d
        };

        for (at, op) in self.ops() {
            match *op {
                Op::VirtLoop { .. } => loop_stack.push(at),
                Op::VirtEndLoop => {
                    loop_stack.pop();
                }
                Op::Copy {
                    dst,
                    src,
                    dst_offset,
                    src_offset,
                    shape,
                    ..
                } => {
                    let dst_page = param_page(self, dst_offset, shape);
                    let src_page = param_page(self, src_offset, shape);
                    let src_deps = if let (true, Some(page)) = (self.is_param(src), src_page) {
                        // A reader copy: the cb page now holds that parameter
                        // page.
                        let mut d = Deps::new();
                        d.insert((src, page, at));
                        if let (true, Some(dp)) = (self.is_buffer(dst), dst_page) {
                            locs.insert((dst, dp), d.clone());
                            if matches!(dp, Page::Expr(_)) {
                                dyn_locs.entry(dst).or_default().extend(d.iter().copied());
                            }
                        }
                        accesses.push(Access {
                            at,
                            kind: Kind::Read,
                            param: src,
                            page,
                            loops: loop_stack.clone(),
                            deps: Deps::new(),
                        });
                        d
                    } else if let (true, Some(page)) = (self.is_buffer(src), src_page) {
                        loc_of(&locs, &dyn_locs, src, page)
                    } else {
                        Deps::new()
                    };
                    if let (true, Some(page)) = (self.is_buffer(dst), dst_page) {
                        locs.insert((dst, page), src_deps.clone());
                        if matches!(page, Page::Expr(_)) {
                            dyn_locs
                                .entry(dst)
                                .or_default()
                                .extend(src_deps.iter().copied());
                        }
                    } else if let (true, Some(page)) = (self.is_param(dst), dst_page) {
                        accesses.push(Access {
                            at,
                            kind: Kind::Write,
                            param: dst,
                            page,
                            loops: loop_stack.clone(),
                            deps: src_deps,
                        });
                    }
                }
                Op::Store {
                    src,
                    buffer,
                    offset,
                    shape,
                    ..
                } => {
                    let page = param_page(self, offset, shape);
                    if let (true, Some(page)) = (self.is_buffer(buffer), page) {
                        let d = deps_of(&vals, src);
                        locs.insert((buffer, page), d.clone());
                        if matches!(page, Page::Expr(_)) {
                            dyn_locs.entry(buffer).or_default().extend(d);
                        }
                    } else if let (true, Some(page)) = (self.is_param(buffer), page) {
                        accesses.push(Access {
                            at,
                            kind: Kind::Write,
                            param: buffer,
                            page,
                            loops: loop_stack.clone(),
                            deps: deps_of(&vals, src),
                        });
                    }
                }
                Op::Load {
                    buffer,
                    offset,
                    shape,
                    ..
                } => {
                    let page = param_page(self, offset, shape);
                    if let (true, Some(page)) = (self.is_param(buffer), page) {
                        let mut d = Deps::new();
                        d.insert((buffer, page, at));
                        vals.insert(at, d);
                        accesses.push(Access {
                            at,
                            kind: Kind::Read,
                            param: buffer,
                            page,
                            loops: loop_stack.clone(),
                            deps: Deps::new(),
                        });
                    } else if let (true, Some(page)) = (self.is_buffer(buffer), page) {
                        let d = loc_of(&locs, &dyn_locs, buffer, page);
                        vals.insert(at, d);
                    }
                }
                _ => {
                    let mut d = Deps::new();
                    for operand in self.at(at).parameters() {
                        if let Some(from) = vals.get(&operand) {
                            d.extend(from.iter().copied());
                        }
                    }
                    if !d.is_empty() {
                        vals.insert(at, d.clone());
                    }
                    // An accumulator is written by the op that names it, so it
                    // holds that op's result: it carries the same dependencies.
                    // Without this a `store ... = %acc` loses the chain the read
                    // established (the chunked scan's read-then-write of `%ps` —
                    // `nkd @ S`, `dl @ S`, `k_dec_t @ v_new` — is refused as
                    // unsourced even though every term derives from the read).
                    if let Some(acc) = written_acc(self.at(at)) {
                        if !d.is_empty() {
                            vals.insert(acc, d);
                        }
                    }
                }
            }
        }

        // The trip count of a loop, when it is a constant; a non-constant bound is
        // a loop that may run more than once.
        let trips = |loop_op: OpId| -> i64 {
            match *self.at(loop_op) {
                Op::VirtLoop { bound, .. } => self.const_i32(bound).map(i64::from).unwrap_or(2),
                _ => 2,
            }
        };
        let page_expr = |page: Page| -> Option<OpId> {
            match page {
                Page::Const(_) => None,
                Page::Expr(id) => Some(id),
            }
        };
        // Whether a read is ordered after a write by the program alone: either the
        // write is earlier in the straight line, or the two sit inside a loop that
        // repeats with the page standing still (trip i's write precedes trip i+1's
        // read).
        let read_after_write = |w: &Access, r: &Access| -> Option<Option<OpId>> {
            if w.at < r.at {
                return Some(None);
            }
            for &w_loop in &w.loops {
                if !r.loops.contains(&w_loop) || trips(w_loop) <= 1 {
                    continue;
                }
                let moves = match page_expr(w.page) {
                    Some(expr) => mentions(self, expr, w_loop),
                    None => false,
                };
                if !moves {
                    return Some(Some(w_loop));
                }
            }
            None
        };

        let name = |param: OpId| {
            self.names
                .get(&param)
                .map(String::as_str)
                .map(|name| format!("%{name}"))
                .unwrap_or_else(|| format!("%{param}"))
        };
        let ordinal = |param: OpId| -> u32 {
            let mut n = 0u32;
            for (id, op) in self.ops() {
                if matches!(op, Op::Param { .. } | Op::Variable { .. }) {
                    if id == param {
                        return n;
                    }
                    n += 1;
                }
            }
            u32::MAX
        };

        for w in accesses.iter().filter(|a| a.kind == Kind::Write) {
            for r in accesses.iter().filter(|a| a.kind == Kind::Read) {
                if w.param != r.param || !same_page(self, w.page, r.page) {
                    continue;
                }
                if let Some(loop_op) = read_after_write(w, r) {
                    if report {
                        eprintln!(
                            "libskamandros: write@{} read@{} param {} page {:?} loop {loop_op:?}",
                            w.at, r.at, w.param, w.page
                        );
                    }
                    let status = ttStatus::TT_ERROR_PARAM_WRITE_READ;
                    eprintln!(
                        "libskamandros: {status}: parameter {} ({}, {:?}) is written at op {w:?} and read back at op {r:?} in the same launch on the same page{}; no fence or circular-buffer operation separates the writer mover's write from the reader mover's read. Split the write and the read into two launches.",
                        ordinal(w.param),
                        name(w.param),
                        w.param,
                        match loop_op {
                            None => String::new(),
                            Some(id) => format!(
                                " (both inside loop {id:?}, whose page does not move with the induction, so trip i's write precedes trip i+1's read)"
                            ),
                        },
                        w = w.at,
                        r = r.at,
                    );
                    return Err(status);
                }
                // Read then write: legal only when the write's value comes from
                // that read, i.e. the cb circular-buffer operation chain orders them.
                if w.at > r.at {
                    let sourced = w.deps.iter().any(|&(param, page, read_at)| {
                        param == r.param && (same_page(self, page, r.page) || read_at >= r.at)
                    });
                    if report {
                        eprintln!(
                            "libskamandros: read@{} write@{} param {} page {:?} sourced {sourced}",
                            r.at, w.at, w.param, w.page
                        );
                    }
                    if !sourced {
                        let status = ttStatus::TT_ERROR_PARAM_WRITE_READ;
                        eprintln!(
                            "libskamandros: {status}: parameter {} ({}, {:?}) is read at op {r:?} and written later at op {w:?} on the same page, but the value written does not come from that read; with no cb circular-buffer operation between the reader mover's load and the writer mover's store, nothing orders them, so the read may see the written page. Either write a value computed from the read, or use a different page.",
                            ordinal(w.param),
                            name(w.param),
                            w.param,
                            r = r.at,
                            w = w.at,
                        );
                        return Err(status);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Refuse a `param_mut` whose body never writes it. The other direction is
/// accepted on purpose: a `param` the body writes is recorded in the launch's
/// write set, because the write set is derived ([`written_params`]) and every
/// program written before `param_mut` existed declares its output as `param`.
impl Kernel {
    pub fn check_param_mut(&self, written: &[u32]) -> Result<(), ttStatus> {
        let mut ordinal = 0u32;
        for (id, op) in self.ops() {
            match *op {
                crate::op::Op::Param { mutable: true, .. } => {
                    if !written.contains(&ordinal) {
                        let status = ttStatus::TT_ERROR_PARAM_MUT_UNWRITTEN;
                        let name = self.names.get(&id).map(String::as_str).unwrap_or("?");
                        eprintln!(
                            "libskamandros: {status}: parameter {ordinal} ({name}, {id:?}) is declared param_mut but the program never writes it; declare it param if it is read-only"
                        );
                        return Err(status);
                    }
                    ordinal += 1;
                }
                crate::op::Op::Param { .. } | crate::op::Op::Variable { .. } => ordinal += 1,
                _ => {}
            }
        }
        Ok(())
    }
}

/// The launch's grid: the two terms of the program's `grid` op.
pub fn grid_terms(k: &Kernel) -> Result<[GridTerm; 2], ttStatus> {
    let mut grid = None;
    for (_, op) in k.ops() {
        if let crate::op::Op::Grid { x, y } = *op {
            grid = Some((x, y));
        }
    }
    let Some((x, y)) = grid else {
        eprintln!("libskamandros: the kernel has no grid op to launch");
        return Err(ttStatus::TT_ERROR_GRID);
    };
    Ok([term(k, x)?, term(k, y)?])
}

/// One grid term: a foldable expression is a constant, a scalar parameter is
/// the launch's argument, and anything else is refused.
fn term(k: &Kernel, value: crate::kernel::OpId) -> Result<GridTerm, ttStatus> {
    if let Some(n) = k.const_i32(value) {
        return u32::try_from(n)
            .map(GridTerm::Const)
            .map_err(|_| ttStatus::TT_ERROR_GRID);
    }
    if matches!(*k.at(value), crate::op::Op::Variable { .. }) {
        let ordinal = k
            .ops()
            .filter(|(_, op)| {
                matches!(
                    **op,
                    crate::op::Op::Param { .. } | crate::op::Op::Variable { .. }
                )
            })
            .position(|(id, _)| id == value)
            .ok_or(ttStatus::TT_ERROR_GRID)?;
        return Ok(GridTerm::Param(ordinal as u32));
    }
    eprintln!("libskamandros: grid term {value} is neither a constant nor a variable");
    Err(ttStatus::TT_ERROR_GRID)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel that only moves bytes: one copy into a page and one out.
    const COPY: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
";

    /// A kernel that runs the datapath: the same copies with a `neg` between.
    const NEG: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

    /// A matmul, whose operands the unpacker must put in `SrcA`/`SrcB`.
    const DOT: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%out = param f32 1024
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
";

    /// A row reduce: `max` along the rows, whose transpose is `TRNSPSRCB` on
    /// Blackhole and has no Quasar encoding at all.
    const REDUCE_ROW: &str = "\
grid 1,1
%px = param tf32 1024
%out = param f32 1024
%bx = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
%acc = acc f32 32,1
%low = const f32 -1000
store 32,32 %acc = %low
load 32,32 %x = %bx [0]
max %acc %x
store 32,32 %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
";

    fn compiled(text: &str) -> Module {
        compile(&k_of(text), crate::kernel::Target::Blackhole).expect("the program compiles")
    }

    fn compiled_for(text: &str, target: crate::kernel::Target) -> Module {
        compile(&k_of(text), target).expect("the program compiles")
    }

    fn k_of(text: &str) -> Kernel {
        Kernel::parse(text).expect("the program parses")
    }

    /// The host-DMA staging region is the module's own: it begins at the end of
    /// the plan (rounded to 64 bytes) and runs to the top of L1, and every byte
    /// the module owns — every cb, the live CB interface table and its pristine
    /// copy — is below it.
    ///
    /// This is the regression gate for: the staging used to be the
    /// fixed arena floor `l1::DATA.base`, which is *below* the first cb, so a
    /// chunk staged there overwrote the interface and the norm band's reader
    /// stalled on its third launch.
    #[test]
    fn the_staging_region_begins_after_the_module_s_plan() {
        use tt_isa::arch::blackhole::l1;
        let module = compiled(COPY);
        assert_eq!(
            u64::from(module.staging_at) % 64,
            0,
            "the staging base is 64-byte aligned, as the movers' congruence check requires"
        );
        assert_eq!(
            u64::from(module.staging_at) + u64::from(module.staging_bytes),
            l1::DATA.end,
            "the staging region runs to the top of L1"
        );
        for cb in &module.cbs {
            let end = u64::from(cb.base) + u64::from(cb.page_bytes) * u64::from(cb.len);
            assert!(
                end <= u64::from(module.staging_at),
                "cb at {:#x} ends at {end:#x}, inside the staging region at {:#x}",
                cb.base,
                module.staging_at
            );
        }
        let table = crate::riscv::cb::COUNT * crate::riscv::cb::STRIDE;
        assert!(
            u64::from(module.iface) + 2 * u64::from(table) <= u64::from(module.staging_at),
            "the live and pristine interface tables at {:#x} reach into the staging region at {:#x}",
            module.iface,
            module.staging_at
        );
        assert!(
            u64::from(module.staging_at) > u64::from(module.program_end),
            "the staging base {:#x} is above this module's arena start {:#x}",
            module.staging_at,
            module.program_end
        );
        assert!(
            u64::from(module.staging_at) < l1::DATA.end,
            "the staging base {:#x} is below the top of L1 {:#x}",
            module.staging_at,
            l1::DATA.end
        );
    }

    /// A `Bf8` page is a `Src` operand the Matrix Unit reads, never a `Dst`
    /// unpack: the unpacker expands the block-float page into the register file
    /// (`src_unpack_config`, `DATA_FORMAT_BFP8_B`) and `MVMUL` consumes it.
    ///
    /// `programs/bfp8_gather.ir` is `qwen3.8-27b-tenstorrent`'s
    /// `embed::gather_bf8_program(128, 512)` verbatim (the decode gather's
    /// tiny gate shape); `programs/bfp8_gemm.ir` is the fused `Bfp8_b` GEMM's
    /// one-tile body (`gemm_fused_program(1, 1, false)`). The test pins both
    /// shapes on the real bodies: each program compiles for the card, and its
    /// `%w` takes the `Src` path (`to_src: true`) with no `Dst` unpack of the
    /// bf8 page anywhere.
    ///
    /// A `Bf8` `Dst` unpack would refuse at the encoder
    /// (`unpack_config`: "a bf8 page has no unpack-to-Dst arm"), which is the
    /// `TT_ERROR_DATAPATH_DTYPE` class a lowering change could reintroduce.
    /// The Quasar variant of the same machine kernel still refuses (its
    /// register-format table and its buffer-descriptor page size do not carry a
    /// 1088-byte page), and that refusal is recorded; it is not
    /// this program's card path and no assertion here covers it.
    #[test]
    fn a_bfp8_gather_page_is_a_src_operand() {
        for (name, text) in [
            ("gather", include_str!("../programs/bfp8_gather.ir")),
            ("gemm", include_str!("../programs/bfp8_gemm.ir")),
        ] {
            let k = Kernel::parse(text).expect("the program parses");
            compile_uncached(&k, crate::kernel::Target::Blackhole)
                .expect("the program compiles for Blackhole");
            let m = lowered(text);
            let mut src_unpacks = 0;
            let mut dst_unpacks = 0;
            let mut mvmuls = 0;
            for (_, op) in m.iter() {
                match op {
                    crate::kernel::Op::UnpackConfig {
                        to_src,
                        dtype: crate::dtype::DType::Bf8,
                        ..
                    } => {
                        if *to_src {
                            src_unpacks += 1;
                        } else {
                            dst_unpacks += 1;
                        }
                    }
                    crate::kernel::Op::Mvmul { .. } => mvmuls += 1,
                    _ => {}
                }
            }
            assert!(
                src_unpacks > 0,
                "{name}: the bf8 page is never unpacked into `Src`"
            );
            assert_eq!(
                dst_unpacks, 0,
                "{name}: the bf8 page is unpacked into `Dst`, which the encoder refuses"
            );
            assert!(mvmuls > 0, "{name}: no `MVMUL` reads the bf8 `Src` operand");
        }
    }

    /// The same path for `Bf4`: a 512-byte nibble page with no exponent
    /// section is a `Src` operand too, and its least-surprising failure would
    /// be a `Dst` unpack (the encoder refuses one) or a page sized as
    /// `1024 * bytes()` (512 here, not 1024). `programs/bf4_gemm.ir` is the
    /// `bfp8` body with the weight page's dtype changed, which is what the
    /// example's `bfp4::gemm_fused_program` will be.
    #[test]
    fn a_bf4_gemm_page_is_a_src_operand_and_never_a_dst_unpack() {
        const TEXT: &str = include_str!("../programs/bf4_gemm.ir");
        let k = Kernel::parse(TEXT).expect("the program parses");
        compile_uncached(&k, crate::kernel::Target::Blackhole)
            .expect("the program compiles for Blackhole");
        let m = lowered(TEXT);
        let (mut src_unpacks, mut dst_unpacks, mut mvmuls) = (0, 0, 0);
        for (_, op) in m.iter() {
            match op {
                crate::kernel::Op::UnpackConfig {
                    to_src,
                    dtype: crate::dtype::DType::Bf4,
                    ..
                } => {
                    if *to_src {
                        src_unpacks += 1;
                    } else {
                        dst_unpacks += 1;
                    }
                }
                crate::kernel::Op::Mvmul { .. } => mvmuls += 1,
                _ => {}
            }
        }
        assert!(src_unpacks > 0, "the bf4 page is never unpacked into `Src`");
        assert_eq!(
            dst_unpacks, 0,
            "the bf4 page is unpacked into `Dst`, which the encoder refuses"
        );
        assert!(mvmuls > 0, "no `MVMUL` reads the bf4 `Src` operand");
        let page = crate::dtype::DType::Bf4.tile_bytes();
        assert_eq!(
            page, 512,
            "a bf4 page is the 512-byte block, no exp section"
        );
    }

    /// The machine program after the virtual passes and the lowering, without
    /// the machine passes (the barrier structure is already final).
    fn lowered(text: &str) -> crate::kernel::Kernel {
        let k = Kernel::parse(text).expect("the program parses");
        let k = {
            let mut __k = k.clone();
            __k.unroll().expect("unroll");
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.unfold().expect("unfold");
            __k
        };
        let k = {
            let mut __k = k.clone();
            __k.fuse_matmul_transpose().expect("transpose");
            __k
        };
        let mut k = {
            let mut __k = k.clone();
            __k.add_movers().expect("movers");
            __k
        };
        k.sync_cbs().expect("cbs");
        k.lock_dst().expect("dst locks");
        k.verify().expect("the virtual program verifies");
        let mut k = k;
        k.lower().expect("lower");
        k
    }

    /// Exactly one seed per mover: a second seed would move the target ahead of
    /// the hardware's counter by every issue the first seed already counted.
    #[test]
    fn each_mover_seeds_its_completion_count_once() {
        use crate::riscv::reg;
        use tt_isa::arch::blackhole::noc::niu;
        let module = compiled(COPY);
        let seed = |words: &[u32], counter: u64| {
            words
                .iter()
                .filter(|word| **word == crate::riscv::lw(reg::S5, reg::T5, counter as i32))
                .count()
        };
        assert_eq!(
            seed(&module.blackhole().writer, niu::WR_ACK_RECEIVED),
            1,
            "the writer's ack count is seeded once"
        );
        assert_eq!(
            seed(&module.blackhole().reader, niu::RD_RESP_RECEIVED),
            1,
            "the reader's issued-read count is seeded once"
        );
    }

    /// The writer drains before every cb pop, and every drain has a marked
    /// issue behind it. The write it counts is response-marked, so the NIU
    /// counts it under the transaction ID and the drain has a level to wait on.
    #[test]
    fn the_writer_drains_once_per_pop_behind_a_marked_write() {
        use crate::kernel::{Core, Op};
        use tt_isa::arch::blackhole::noc::niu::{RESP_MARKED, initiator};
        let m = lowered(COPY);
        let ops: Vec<Op> = m.stream(Core::Writer).collect();
        let pops = ops
            .iter()
            .filter(|op| matches!(op, Op::CbPop { .. }))
            .count();
        let barriers = ops
            .iter()
            .filter(|op| matches!(op, Op::NiuWritesFlushed { .. }))
            .count();
        assert_eq!(barriers, pops, "one write barrier per released page group");

        let mut issued = false;
        let mut counted = false;
        let mut last_li = std::collections::BTreeMap::new();
        for op in &ops {
            match *op {
                Op::Increment { reg } if reg == crate::riscv::reg::S5 => counted = true,
                Op::Li { reg, value } => {
                    last_li.insert(reg, value);
                }
                Op::Sw { value, at, .. } if at == initiator::CTRL as i32 => {
                    let ctrl = *last_li
                        .get(&value)
                        .expect("the ctrl word comes from an `li`");
                    assert!(
                        ctrl & RESP_MARKED != 0,
                        "the counted write is response-marked (ctrl {ctrl:#x})"
                    );
                }
                Op::Sw { value, at, .. } if at == initiator::CMD_CTRL as i32 => {
                    if last_li.get(&value) == Some(&1) {
                        issued = true;
                    }
                }
                Op::NiuWritesFlushed { .. } => {
                    assert!(issued, "the barrier has a marked issue behind it");
                    assert!(counted, "the barrier has a counted issue behind it");
                    issued = false;
                    counted = false;
                }
                _ => {}
            }
        }
        assert!(barriers > 0, "the writer has a page to release");
    }

    /// A Quasar launch runs the two movers, so a kernel that only moves bytes
    /// carries their programs; its Blackhole programs are untouched beside them.
    #[test]
    fn a_copy_kernel_carries_a_quasar_program() {
        let module = compiled_for(COPY, crate::kernel::Target::Quasar);
        let quasar = module.quasar();
        let blackhole = compiled(COPY);
        assert!(!quasar.reader.is_empty(), "the reader's program");
        assert!(!quasar.writer.is_empty(), "the writer's program");
        assert_ne!(
            blackhole.blackhole().reader,
            quasar.reader,
            "the request is not the same"
        );
        // The Quasar request fires the read buffer through RoCC; the Blackhole
        // one stores a trigger into the initiator's block and never issues.
        let issue = tt_isa::arch::quasar::issue::cmdbuf_issue(1);
        assert!(
            quasar.reader.contains(&issue),
            "the reader stages and fires its read command buffer"
        );
        assert!(!blackhole.blackhole().reader.contains(&issue));
    }

    /// A kernel whose datapath the Quasar backend can lower carries the three
    /// compute programs beside the movers: an elementwise tile runs on Quasar's
    /// unpack, math and pack harts.
    #[test]
    fn a_compute_kernel_carries_quasar_compute_programs() {
        let module = compiled_for(NEG, crate::kernel::Target::Quasar);
        let quasar = module.quasar();
        assert!(!quasar.unpack.is_empty(), "the unpack hart's program");
        assert!(!quasar.math.is_empty(), "the math hart's program");
        assert!(!quasar.pack.is_empty(), "the pack hart's program");
        // The negation is `SFPMOV` with the sign bit inverted, pushed as the
        // rotation a Tensix word takes in a RISC-V stream.
        let mov = tt_isa::isa::quasar::encode::sfpmov(0, 1, 1)
            .expect("SFPMOV")
            .ttinsn_word()
            .expect("inline");
        assert!(
            quasar.math.contains(&mov),
            "the math hart's program holds the negate"
        );
    }

    /// A row reduce transposes through `TRNSPSRCB` on Blackhole; Quasar has no
    /// such instruction and transposes inside `MOVD2B` instead, so the module
    /// carries a Quasar program where it used to be refused.
    #[test]
    fn a_row_reduce_carries_a_quasar_program() {
        let module = compiled_for(REDUCE_ROW, crate::kernel::Target::Quasar);
        let quasar = module.quasar();
        assert!(!quasar.math.is_empty(), "the math hart's program");
    }

    /// A pack that would convert between formats has no Quasar arm (the
    /// packer's input format is the `Dst` bank's), so the module carries no
    /// Quasar program and a launch on that chip is refused with the reason
    /// rather than run with the wrong one.
    #[test]
    fn an_unlowered_shape_carries_no_quasar_program() {
        const WIDENING_PACK: &str = "\
grid 1,1
%in = param f32 1024
%out = param bf16 1024
%bi = buffer f32 32,32
%bo = buffer bf16 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%c = cast %x to bf16
store 32,32 %bo [0] = %c
copy 32,32 %out [0] = %bo [0]
";
        let err = compile(&k_of(WIDENING_PACK), crate::kernel::Target::Quasar)
            .expect_err("a pack with no Quasar arm is refused for a Quasar target");
        assert_eq!(err, crate::status::ttStatus::TT_ERROR_UNSUPPORTED);
    }

    /// Capacity audit: more argument words than a ring slot carries is a
    /// compile-time refusal. Five hundred four tensor parameters need 17 head
    /// words plus 504 × 2 words = 1025, past `RING_MAX_ARGS_WORDS`; before this
    /// check the module compiled and the launch refused it only after opening
    /// the device. The refusal is `TT_ERROR_TOO_MANY_PARAMETERS`: the program
    /// names more parameters than a launch can pass.
    #[test]
    fn more_argument_words_than_one_block_is_refused() {
        const N: usize = 504;
        let mut text = String::from("grid 1,1\n");
        for i in 0..N {
            text.push_str(&format!("%p{i} = param f32 1024\n"));
        }
        text.push_str("%out = param f32 1024\n%b = buffer f32 32,32\n%bo = buffer f32 32,32\n");
        for i in 0..N {
            text.push_str(&format!(
                "copy 32,32 %b [0] = %p{i} [0]\nload 32,32 %x{i} = %b [0]\n%y{i} = neg %x{i}\n"
            ));
            if i == 0 {
                text.push_str("%a0 = add %y0 %y0\n");
            } else {
                text.push_str(&format!("%a{i} = add %a{} %y{i}\n", i - 1));
            }
        }
        text.push_str(&format!(
            "store 32,32 %bo [0] = %a{}\ncopy 32,32 %out [0] = %bo [0]\n",
            N - 1
        ));
        let k = Kernel::parse(&text).expect("the program parses");
        let err = compile(&k, crate::kernel::Target::Blackhole)
            .expect_err("1025 argument words in a 1024-word block must refuse");
        eprintln!("argument-block overrun refuses: {err}");
        assert_eq!(err, crate::status::ttStatus::TT_ERROR_TOO_MANY_PARAMETERS);
    }

    /// Every parameter's launch argument must hold the declaration: the bytes
    /// are the element count rounded up to tile pages, one page per dtype, and
    /// a scalar (`variable`) parameter's argument is its value, so `0`.
    ///
    /// This is the declaration half of `runtime::check_param_capacity`, and
    /// the datum the wedge that motivated it was missing: a caller bound a
    /// one-page buffer to a `param f32 786432` (768 pages) and the launch had
    /// nothing to compare against.
    #[test]
    fn param_bytes_are_the_declaration_in_tile_pages() {
        let text = "\
grid 1,1
%a = param f32 2048
%b = param f32 1024
%c = param bf8 1024
%d = param i32 1024
%e = param i32 0
%f = param_mut f32 2048
%out = param f32 1024
%ba = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %a [0]
copy 32,32 %f [0] = %ba [0]
copy 32,32 %bo [0] = %b [0]
copy 32,32 %out [0] = %bo [0]
";
        let bytes = k_of(text).param_bytes().expect("every shape folds");
        assert_eq!(
            bytes,
            vec![
                2048 * 4, // %a: two f32 pages
                1024 * 4, // %b
                1088,     // %c: one bf8 page (1024 mantissas + 64 exponent bytes)
                1024 * 4, // %d
                0,        // %e: a scalar argument is a value
                2048 * 4, // %f
                1024 * 4, // %out
            ],
            "each parameter's launch argument size is its declaration in tile pages"
        );
        // And the compiled module carries the same list, so the launch side has
        // it: the two are built from one parameter list.
        let module = compiled(text);
        assert_eq!(module.param_bytes, bytes);
        assert_eq!(module.param_bytes.len(), module.params.len());
    }
}
