// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Debug rendering: the machine kernel's MIR, and the words each role encodes
//! to.
//!
//! The MIR is the compiler's own form ([`crate::kernel::Kernel`]'s
//! `Display`), one line per op. Below it, an encoded role is RISC-V with Tensix
//! words inline, so the listing decodes both: a Tensix entry prints its
//! mnemonic and encoded fields, a RISC-V word prints its mnemonic and operands
//! (with a branch's target as the word index it lands on). That is what makes
//! a program whose *encoding* is wrong readable — a bad `lw` is a line, not a
//! word to decode by hand.
//!
//! `SKAM_DEBUG` is one numeric verbosity level, 0 (quiet) through 5 (everything):
//!
//! 1. runtime launch/ring milestones, compiler pass start/end timing (with a
//!    `SLOW` marker past one second), allocator/encoder warnings and refusals;
//! 2. pass summaries (edge selection, elision) and the compact kernel overview
//!    (target, slots, sections, cbs, semaphores, op counts);
//! 3. the full machine kernel listing (`MachineListing`), reg_sync edge maps
//!    and the reg_sync handshake table (post/take positions, execution counts,
//!    enclosing loops and consumer guards, one line per entry);
//! 4. synchronization detail: scheduled order, cb accesses, semaphore credits,
//!    unpack config contexts, per-pass `DstId` traces and verifier details;
//! 5. everything: virtual kernel, per-role MIR, encoded programs, placed program
//!    addresses and per-instruction source tags.

use core::fmt;

use crate::kernel::Kernel;
use crate::passes::encode::{Elem, Stream};
use crate::status::ttStatus;

/// Debug verbosity levels: each number turns on its own output and every lower
/// level's output.
pub(crate) const DEBUG_EVENTS: u8 = 1;
pub(crate) const DEBUG_SUMMARY: u8 = 2;
pub(crate) const DEBUG_KERNEL: u8 = 3;
pub(crate) const DEBUG_SYNC: u8 = 4;
pub(crate) const DEBUG_RAW: u8 = 5;

/// The numeric `SKAM_DEBUG` level, clamped to 0..=5. Read on demand so a test
/// can set it per case in one process.
pub(crate) fn debug_level() -> u8 {
    match std::env::var("SKAM_DEBUG") {
        Ok(value) => value.trim().parse::<u8>().map_or(1, |level| level.min(5)),
        Err(_) => 0,
    }
}

pub(crate) fn debug_at(level: u8) -> bool {
    debug_level() >= level
}

/// The encoder's per-instruction source tags are the raw (level 5) listing.
pub(crate) fn listing() -> bool {
    debug_at(DEBUG_RAW)
}

/// A pass has run for longer than this; `SKAM_DEBUG=1` marks its end line
/// `SLOW`, so a stuck or quadratic pass is visible without a rebuild.
const SLOW_STAGE: core::time::Duration = core::time::Duration::from_secs(1);

/// One timed compile stage. At `SKAM_DEBUG=1` its construction prints the
/// stage's start and op count and its drop prints the elapsed time, so a run
/// that is slow or stuck names the pass immediately. Even a failed pass prints
/// its end line because the guard is dropped on every exit path.
pub(crate) struct Stage {
    name: &'static str,
    ops: usize,
    start: std::time::Instant,
    enabled: bool,
}

impl Stage {
    pub(crate) fn new(name: &'static str, ops: usize) -> Self {
        let enabled = debug_at(DEBUG_EVENTS);
        if enabled {
            eprintln!("--- pass {name}: start ({ops} ops) ---");
        }
        Self { name, ops, start: std::time::Instant::now(), enabled }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        if !self.enabled {
            return;
        }
        let elapsed = self.start.elapsed();
        let slow = if elapsed >= SLOW_STAGE { " SLOW" } else { "" };
        eprintln!("--- pass {}: {:.3}s ({} ops){slow} ---", self.name, elapsed.as_secs_f64(), self.ops);
    }
}

/// Print the machine state according to `SKAM_DEBUG`: the compact kernel
/// summary at 2, the scheduled machine listing at 3, and cb accesses,
/// semaphore credits and config contexts at 4.
impl Kernel {
    pub fn print_machine(&self) {
        let level = debug_level();
        if level == 0 {
            return;
        }
        eprintln!("--- debug level {level} (machine kernel) ---");
        if level >= DEBUG_SUMMARY {
            self.print_kernel_summary();
        }
        if level >= DEBUG_KERNEL {
            eprintln!("--- machine kernel ---\n{}", crate::kernel::MachineListing(self));
        }
        if level >= DEBUG_SYNC {
            self.print_cbs();
            self.print_sems();
            self.print_contexts();
        }
    }

    /// The compact overview at level 2: every allocation and counter that a
    /// failure usually depends on, without the op listing.
    fn print_kernel_summary(&self) {
        eprintln!("target = {:?}, dst mode = {}", self.target, if self.dst_is_16_bit { "16-bit" } else { "32-bit" });
        let mut counts = [0usize; 5];
        let mut recorded = 0usize;
        if let Ok(mask) = self.replay_mask() {
            for (at, (core, _)) in self.iter().enumerate() {
                counts[core.slot()] += 1;
                if mask[at] {
                    recorded += 1;
                }
            }
        }
        eprintln!(
            "ops = {} (reader {}, unpack {}, math {}, pack {}, writer {}), recorded = {recorded}, dst slots = {}",
            self.len(),
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            counts[4],
            self.dst_slots()
        );
        for (id, info) in self.dsts.iter() {
            eprintln!("dst{} = {} {},{} section {}", id.0, info.dtype.name(), info.shape[0], info.shape[1], info.section);
        }
        for (id, info) in self.cbs.iter() {
            eprintln!(
                "cb{} = {} {},{} x{} (page {} B) @{:#x}..{:#x} iface {:#x}",
                id.0,
                info.dtype.name(),
                info.page[0],
                info.page[1],
                info.len,
                info.page_bytes,
                info.base,
                info.base + info.len as u32 * info.page_bytes,
                info.iface_entry
            );
        }
        eprintln!("sems = {:?}", self.sems);
        eprintln!("l1 sem count = {} base = {:#x} init = {:?}", self.l1_sem_count, self.l1_sem_base, self.l1_sem_init);
    }
}

/// One circular buffer access, as the debugger and the verifier both see it.
struct Access {
    role: &'static str,
    kind: &'static str,
    index: usize,
    /// How many loops enclose the access. A push in a prologue runs once for
    /// the launch; one inside a loop runs once per trip.
    depth: usize,
    pages: u32,
}

/// Every circular buffer access in the machine kernel, in program order.
///
/// `index` is the op's index in its role's stream, the tag the encoded listing
/// prints beside each word; `depth` is the number of enclosing `Loop` ops.
fn cb_accesses(m: &Kernel) -> Vec<(u16, Access)> {
    use crate::kernel::{Core, Op};
    let mut depth = [0usize; 5];
    let mut nth = [0usize; 5];
    let mut accesses = Vec::new();
    for (core, op) in m.iter() {
        let slot = core.slot();
        let n = nth[slot];
        nth[slot] += 1;
        match *op {
            Op::Loop { .. } => {
                depth[slot] += 1;
                continue;
            }
            Op::EndLoop => {
                depth[slot] = depth[slot].saturating_sub(1);
                continue;
            }
            _ => {}
        }
        let (kind, cb, pages) = match *op {
            Op::CbWait { cb, n } => ("wait", cb, n),
            Op::CbPop { cb, n } => ("pop", cb, n),
            Op::CbReserve { cb, n } => ("reserve", cb, n),
            Op::CbPush { cb, n } => ("push", cb, n),
            _ => continue,
        };
        let role = match core {
            Core::Reader => "reader",
            Core::Unpack => "unpack",
            Core::Math => "math",
            Core::Pack => "pack",
            Core::Writer => "writer",
        };
        accesses.push((cb.0, Access { role, kind, index: n, depth: depth[slot], pages }));
    }
    accesses
}

/// The pages each direction moves per loop trip for one cb: `(push, wait, pop,
/// reserve)`. `None` when some access runs outside every loop, which has no
/// per-trip count.
fn cb_per_trip(accesses: &[(u16, Access)], id: u16) -> Option<(u32, u32, u32, u32)> {
    let mut sums = (0, 0, 0, 0);
    for (_, a) in accesses.iter().filter(|(cb, _)| *cb == id) {
        if a.depth == 0 {
            return None;
        }
        match a.kind {
            "push" => sums.0 += a.pages,
            "wait" => sums.1 += a.pages,
            "pop" => sums.2 += a.pages,
            "reserve" => sums.3 += a.pages,
            _ => {}
        }
    }
    Some(sums)
}

/// Print every circular buffer's accesses (level 4).
///
/// One line per cb with its page shape and the pages it holds, then every
/// access in program order as `role kind#index @depth pages`. Below them, the
/// pages each direction moves per trip: a producer that publishes once per trip
/// against a consumer that waits twice, or a push outside the loop against a
/// wait inside it, is named instead of read out of five streams. That is the
/// cb-side twin of `reg_sync`'s per-section dump.
impl Kernel {
    pub fn print_cbs(&self) {
        let accesses = cb_accesses(self);
        eprintln!("--- cb accesses ---");
        for (cb, info) in self.cbs.iter() {
            eprintln!(
                "cb{} = {} {},{} x{} @0x{:x} iface 0x{:x}",
                cb.0,
                info.dtype.name(),
                info.page[0],
                info.page[1],
                info.len,
                info.base,
                info.iface_entry
            );
            for (_, a) in accesses.iter().filter(|(id, _)| *id == cb.0) {
                eprintln!("  {:<6} {}#{} @depth {} pages {}", a.role, a.kind, a.index, a.depth, a.pages);
            }
            if let Some((push, wait, pop, reserve)) = cb_per_trip(&accesses, cb.0) {
                eprintln!("  per trip: push {push}, wait {wait}, pop {pop}, reserve {reserve}");
                if push != wait {
                    eprintln!("  MISMATCH: push {push} against wait {wait}");
                }
                if pop != reserve {
                    eprintln!("  MISMATCH: pop {pop} against reserve {reserve}");
                }
            }
        }
    }
}

/// Print each semaphore's credits per loop trip (level 4).
///
/// The cb dump's twin for the semaphore side: every `SemPost`/`SemPostBare` is
/// a page's worth of credit published, every `SemWait`/`SemGet` takes one, and
/// `SemWaitNoGet` only peeks (`semwaitn`). A semaphore that is taken but never
/// posted is the rung missing between two roles — the seam the unary loop had
/// when the unpack's post had no matching math wait.
impl Kernel {
    pub fn print_sems(&self) {
        use crate::kernel::{Core, Op};
        let mut depth = [0usize; 5];
        let mut nth = [0usize; 5];
        // (sem, role, kind, index, depth, per-trip?)
        struct Use {
            role: &'static str,
            kind: &'static str,
            index: usize,
            depth: usize,
        }
        let mut uses: Vec<(u8, Use)> = Vec::new();
        for (core, op) in self.iter() {
            let slot = core.slot();
            let n = nth[slot];
            nth[slot] += 1;
            match *op {
                Op::Loop { .. } => {
                    depth[slot] += 1;
                    continue;
                }
                Op::EndLoop => {
                    depth[slot] = depth[slot].saturating_sub(1);
                    continue;
                }
                _ => {}
            }
            let (kind, sem) = match *op {
                Op::SemWait { sem, .. } => ("take", sem),
                Op::SemGet { sem } => ("get", sem),
                Op::SemWaitNoGet { sem, .. } => ("peek", sem),
                Op::SemWaitFree { sem } => ("free", sem),
                Op::SemPost { sem } | Op::SemPostBare { sem } => ("post", sem),
                _ => continue,
            };
            let role = match core {
                Core::Reader => "reader",
                Core::Unpack => "unpack",
                Core::Math => "math",
                Core::Pack => "pack",
                Core::Writer => "writer",
            };
            uses.push((sem, Use { role, kind, index: n, depth: depth[slot] }));
        }
        eprintln!("--- semaphore credits ---");
        for (sem, _) in self.sems.iter() {
            let mut line = format!("sem{sem}:");
            let mut posts = 0u32;
            let mut takes = 0u32;
            let mut all_inside = true;
            for (id, u) in uses.iter().filter(|(id, _)| id == sem) {
                line.push_str(&format!(" {} {}#{}@{}", u.role, u.kind, u.index, u.depth));
                if u.depth == 0 {
                    all_inside = false;
                    continue;
                }
                match u.kind {
                    "post" => posts += 1,
                    "take" | "get" => takes += 1,
                    _ => {}
                }
                let _ = id;
            }
            eprintln!("{line}");
            if all_inside {
                eprintln!("  per trip: post {posts}, take {takes}");
                if posts != takes {
                    eprintln!("  MISMATCH: post {posts} against take {takes}");
                }
            }
        }
    }
}

/// One `Unpacr` as [`unpack_trips`]'s walk sees it: the trip it falls on, the
/// config context its unit's last base write targeted, and the context the
/// thread word selects there. [`unpack_contexts`] refuses on `write_context !=
/// selected`; [`contexts`] prints every row.
pub(crate) struct UnpackTrip {
    /// The innermost enclosing loop's trip, counted the way the refusal's
    /// message counts it (1 on the body's first pass, 0 outside every loop).
    pub trip: u32,
    /// The `Unpacr`'s op index.
    pub op: usize,
    pub unit: u8,
    /// The context the unit's last base write (`Wrcfg` or scalar `Li`) named.
    pub write_context: u16,
    /// The context the thread word selects at the `Unpacr`.
    pub selected: u16,
    /// The op index of that last base write.
    pub write_op: usize,
    /// The op index of the thread word that set `selected`, or `None` when
    /// none was seen (startup leaves context 0 selected).
    pub sel_op: Option<usize>,
}

/// The config-context walk as data: one row per `Unpacr` whose unit has had a
/// base write, in walk order. Each loop's body is walked three trips (a loop
/// that states its count only that many), so a row's `trip` is the number the
/// refusal's message names.
fn unpack_trips(m: &Kernel) -> Vec<UnpackTrip> {
    use crate::kernel::Op;
    use tt_isa::cfg::blackhole::{thcon, thread};
    let bases = [
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC1_REG3_Base_address.addr32(),
    ];
    let cfg_base = <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE;
    let context_word = thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32();
    // The unit and target context a base write's cfg word names.
    let target = |cfg: u16| -> Option<(usize, u16)> {
        if cfg == bases[0] || cfg == bases[0] + 1 {
            Some((0, cfg - bases[0]))
        } else if cfg == bases[1] || cfg == bases[1] + 1 {
            Some((1, cfg - bases[1]))
        } else {
            None
        }
    };
    // The context of the last base write per unit, and the context the thread
    // word selects; kernel startup leaves context 0 selected.
    let mut last: [Option<(u16, usize)>; 2] = [None, None];
    let mut sel = 0u16;
    let mut sel_at: Option<usize> = None;
    let mut trips: Vec<UnpackTrip> = Vec::new();
    let mut i = 0usize;
    // (body start, trips done, trips to walk) of each enclosing loop, innermost
    // last. A loop that states its count is walked no more trips than it has,
    // so a one-trip body cannot produce a carryover that never happens; a count
    // in a register is walked three, because the program must be right for
    // every trip the hardware can take.
    let mut loops: Vec<(usize, u32, u32)> = Vec::new();
    let entries = m.snapshot();
    while i < entries.len() {
        match entries[i].1 {
            Op::Loop { count } => {
                loops.push((i + 1, 0, count.clamp(1, 3)));
                i += 1;
                continue;
            }
            Op::LoopReg { .. } => {
                loops.push((i + 1, 0, 3));
                i += 1;
                continue;
            }
            Op::EndLoop => {
                if let Some((start, done, walk)) = loops.last_mut() {
                    *done += 1;
                    if *done < *walk {
                        i = *start;
                        continue;
                    }
                    loops.pop();
                }
                i += 1;
                continue;
            }
            Op::ThreadWord { addr, value } if addr == context_word => {
                sel = value & 1;
                sel_at = Some(i);
            }
            Op::Wrcfg { cfg, .. } => {
                if let Some((unit, ctx)) = target(cfg) {
                    last[unit] = Some((ctx, i));
                }
            }
            Op::Li { value, .. } => {
                if let Some(at) = u64::from(value).checked_sub(cfg_base) {
                    if at % 4 == 0 {
                        if let Ok(cfg) = u16::try_from(at / 4) {
                            if let Some((unit, ctx)) = target(cfg) {
                                last[unit] = Some((ctx, i));
                            }
                        }
                    }
                }
            }
            Op::Unpacr { unit, .. } => {
                if let Some((ctx, wpos)) = last[unit as usize] {
                    trips.push(UnpackTrip {
                        trip: loops.last().map_or(0, |&(_, done, _)| done + 1),
                        op: i,
                        unit,
                        write_context: ctx,
                        selected: sel,
                        write_op: wpos,
                        sel_op: sel_at,
                    });
                }
            }
            _ => {}
        }
        i += 1;
    }
    trips
}

/// Which loop trip changes an unpacker's base context: one line per `Unpacr`
/// the walk sees, the rows [`unpack_contexts`] refuses on.
impl Kernel {
    pub fn print_contexts(&self) {
        if !debug_at(DEBUG_SYNC) {
            return;
        }
        for trip in unpack_trips(self) {
            eprintln!(
                "trip {:<2} op {:>4} unpack {}  write ctx {} (op {:>4})  selected ctx {} (thread word op {}){}",
                trip.trip,
                trip.op,
                trip.unit,
                trip.write_context,
                trip.write_op,
                trip.selected,
                trip.sel_op.map_or_else(|| "-".to_owned(), |at| at.to_string()),
                if trip.write_context != trip.selected {
                    "  MISMATCH"
                } else {
                    ""
                },
            );
        }
    }
}

/// Check what the debugger prints: a launch whose
/// circular buffers move a different number of pages in than out per trip is
/// refused by name instead of being read off a dump.
///
/// The check is the printed credit table without the print: every cb whose
/// accesses all sit inside a loop must push as many pages as its consumer
/// waits for and return as many as it reserves. A prologue push is one page per
/// launch and is skipped, so a cb that is filled once and drained in a loop is
/// not refused. It also refuses a program in which an `UNPACR` reads a config
/// context its unit's last base write did not target ([`unpack_contexts`]).
pub(crate) fn verify(m: &Kernel) -> Result<(), ttStatus> {
    if !cfg!(debug_assertions) {
        return Ok(());
    }
    let unscheduled = crate::kernel::order(m).unscheduled();
    if unscheduled > 0 {
        return Err(crate::status::internal_bug(format!(
            "the scheduled order is incomplete: {unscheduled} op(s) are in a synchronization cycle (SKAM_DEBUG=4 prints them)"
        )));
    }
    unpack_contexts(m)?;
    Ok(())
}

/// Refuse a program in which an `UNPACR` reads a config context its unit's
/// last base write did not target.
///
/// `UNPACR` reads the unpacker's base address from the context the thread's
/// `UNPACK_MISC_CFG_CfgContextOffset` selects, while a base write (`Wrcfg`, or
/// the scalar store's `Li`) names its context by cfg word: SEC0's base is
/// unit 0, SEC1's is unit 1, the word itself is context 0, the word after it
/// context 1. The mismatch is loop-carried: a body that writes both operands'
/// bases and flips the thread word between them leaves the flip's context
/// selected entering the next trip, so every trip after the first unpacks the
/// other operand's page while the machine listing looks identical per trip.
/// Each loop's body is therefore walked three trips: the selected context is
/// one bit, so trip 2 carries every seam a loop can.
fn unpack_contexts(m: &Kernel) -> Result<(), ttStatus> {
    for trip in unpack_trips(m) {
        if trip.write_context != trip.selected {
            let selected = trip.sel_op.map_or_else(
                || "no thread word was seen (startup leaves context 0)".to_owned(),
                |at| format!("the thread word at op {at}"),
            );
            let later = if trip.trip > 1 {
                format!("this is loop trip {}, so ", trip.trip)
            } else {
                String::new()
            };
            return Err(crate::status::internal_bug(format!(
                "op {} unpacks unit {} while {selected} selects config context {}, but unit {}'s last base write (op {}) targeted context {}: {later}the unpacker reads the other context's base, i.e. the other operand's page or a stale one (SKAM_DEBUG=4 prints the order and contexts)",
                trip.op, trip.unit, trip.selected, trip.unit, trip.write_op, trip.write_context,
            )));
        }
    }
    Ok(())
}

/// Print every role's encoded program at level 5.
pub(crate) fn programs(w: &crate::passes::encode::Words) {
    if !debug_at(DEBUG_RAW) {
        return;
    }
    eprintln!("--- encoded programs ---");
    for (name, program) in w.programs() {
        // The split matters before a run: a role whose words are mostly TTI
        // pushes is bounded by the tensix queue, one that is mostly RISC-V is
        // bounded by its own core.
        let elems = program.rendered();
        let tensix = elems.iter().filter(|e| matches!(e, Elem::Tensix(_))).count();
        eprintln!("{name} ({} words: {tensix} tensix, {} riscv):\n{program}", elems.len(), elems.len() - tensix);
    }
}

impl fmt::Display for Stream {
    /// One line per word: the Tensix instructions and the RISC-V around them,
    /// in the order the core executes them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.elems.is_empty() {
            return Ok(());
        }
        for (at, elem) in self.rendered().iter().enumerate() {
            write!(f, "{at:4}: ")?;
            if let Elem::Riscv(word) = elem {
                write!(f, "{word:#010x} ")?;
            }
            let source = self.source(at);
            match elem {
                Elem::Tensix(instruction) => {
                    let def = instruction.def();
                    write!(f, "ttinsn {:<16}", def.mnemonic())?;
                    for field in def.fields() {
                        write!(f, " {}={}", field.name(), field.extract(instruction.word()))?;
                    }
                    write!(f, "  ; {:#010x}", instruction.word())?;
                }
                Elem::Riscv(word) => {
                    write!(f, "{}", riscv(*word, at))?;
                }
            }
            if let Some(op) = source {
                write!(f, "  ; #{op}")?;
                if let Some(text) = self.op_text.get(op as usize) {
                    write!(f, " {text}")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// The RISC-V registers a role program may name, by number.
const REGS: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3",
    "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
];

fn reg(n: u32) -> &'static str {
    REGS[n as usize & 31]
}

/// A two's complement immediate, sign-extended from `bits`.
fn sext(value: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((value << shift) as i32) >> shift
}

/// One RISC-V word of a role program, at word index `at` (a branch target is
/// printed as the index it lands on, which is what the listing's first column
/// is).
pub fn riscv(word: u32, at: usize) -> String {
    let opcode = word & 0x7f;
    let rd = (word >> 7) & 31;
    let funct3 = (word >> 12) & 7;
    let rs1 = (word >> 15) & 31;
    let rs2 = (word >> 20) & 31;
    let funct7 = word >> 25;
    let i_imm = sext(word >> 20, 12);
    let s_imm = sext(((word >> 25) << 5) | ((word >> 7) & 31), 12);
    let b_imm = sext(
        (((word >> 31) & 1) << 12) | (((word >> 7) & 1) << 11) | (((word >> 25) & 0x3f) << 5) | (((word >> 8) & 0xf) << 1),
        13,
    );
    let j_imm = sext(
        (((word >> 31) & 1) << 20) | (((word >> 12) & 0xff) << 12) | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3ff) << 1),
        21,
    );
    let target = |bytes: i32| at as i64 + i64::from(bytes) / 4;
    match opcode {
        0x37 => format!("lui    {}, {:#x}", reg(rd), word & 0xffff_f000),
        0x17 => format!("auipc  {}, {:#x}", reg(rd), word >> 12),
        0x6f => format!("jal    {}, {}", reg(rd), target(j_imm)),
        0x67 => format!("jalr   {}, {i_imm}({})", reg(rd), reg(rs1)),
        0x63 => {
            let name = match funct3 {
                0 => "beq",
                1 => "bne",
                4 => "blt",
                5 => "bge",
                6 => "bltu",
                7 => "bgeu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {}, {target}", reg(rs1), reg(rs2), target = target(b_imm))
        }
        0x03 => {
            let name = match funct3 {
                0 => "lb",
                1 => "lh",
                2 => "lw",
                4 => "lbu",
                5 => "lhu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {i_imm}({})", reg(rd), reg(rs1))
        }
        0x23 => {
            let name = match funct3 {
                0 => "sb",
                1 => "sh",
                2 => "sw",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {s_imm}({})", reg(rs2), reg(rs1))
        }
        0x13 => {
            let mut out = String::new();
            let name = match funct3 {
                0 => "addi",
                1 => {
                    out = format!("slli   {}, {}, {rs2}", reg(rd), reg(rs1));
                    ""
                }
                2 => "slti",
                3 => "sltiu",
                4 => "xori",
                5 => {
                    out = format!("{} {}, {}, {rs2}", if funct7 == 0x20 { "srai" } else { "srli" }, reg(rd), reg(rs1));
                    ""
                }
                6 => "ori",
                7 => "andi",
                _ => return format!(".word  {word:#010x}"),
            };
            if out.is_empty() {
                format!("{name:<6} {}, {}, {i_imm}", reg(rd), reg(rs1))
            } else {
                out
            }
        }
        0x33 => {
            let name = match (funct7, funct3) {
                (0x00, 0) => "add",
                (0x20, 0) => "sub",
                (0x00, 1) => "sll",
                (0x00, 2) => "slt",
                (0x00, 3) => "sltu",
                (0x00, 4) => "xor",
                (0x00, 5) => "srl",
                (0x20, 5) => "sra",
                (0x00, 6) => "or",
                (0x00, 7) => "and",
                (0x01, 0) => "mul",
                (0x01, 1) => "mulh",
                (0x01, 2) => "mulhsu",
                (0x01, 3) => "mulhu",
                (0x01, 4) => "div",
                (0x01, 5) => "divu",
                (0x01, 6) => "rem",
                (0x01, 7) => "remu",
                _ => return format!(".word  {word:#010x}"),
            };
            format!("{name:<6} {}, {}, {}", reg(rd), reg(rs1), reg(rs2))
        }
        // Quasar RoCC: `tt.rocc.cmdbuf_*` (custom-0) and `tt.rocc.scmdbuf_*`
        // (custom-1), fields per `tt_isa::arch::quasar::issue` (funct7 low six
        // bits carry the register or function, bit 6 the buffer). Without
        // these arms a Quasar mover listing is raw hex at exactly the
        // instructions a wrong-address bug lives in.
        0x0b => {
            let buf = (funct7 >> 6) & 1;
            let code = funct7 & 0x3f;
            match funct3 {
                2 => format!("cmdbuf_wr_reg {buf}, {code}, {}", reg(rs1)),
                4 => format!("cmdbuf_rd_reg {buf}, {code}, {}", reg(rd)),
                6 => format!("cmdbuf_status {buf}, {code}, {}, {}", reg(rd), reg(rs1)),
                _ if code == 0x3f => format!("cmdbuf_issue {buf}"),
                _ if code == 0x3b => format!("cmdbuf_reset {buf}"),
                _ => format!(".word  {word:#010x}"),
            }
        }
        0x2b => {
            let code = funct7 & 0x3f;
            match funct3 {
                2 => format!("scmdbuf_wr_reg {code}, {}", reg(rs1)),
                4 => format!("scmdbuf_rd_reg {code}, {}", reg(rd)),
                6 if code == 0x3c => format!("scmdbuf_tr_ack {}", reg(rd)),
                6 if code == 0x3d => format!("scmdbuf_wr_sent {}", reg(rd)),
                _ if code == 0x3f => "scmdbuf_issue".to_string(),
                _ if code == 0x3b => "scmdbuf_reset".to_string(),
                _ => format!(".word  {word:#010x}"),
            }
        }
        0x0f => "fence".to_string(),
        0x73 => match (funct3, word >> 20) {
            (0, 0) => "ecall".to_string(),
            (0, 1) => "ebreak".to_string(),
            (1, 0) => "fence.i".to_string(),
            _ => format!(".word  {word:#010x}"),
        },
        _ => format!(".word  {word:#010x}"),
    }
}
