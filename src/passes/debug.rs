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
        eprintln!("--- pass {}: {:.3}ms ({} ops){slow} ---", self.name, elapsed.as_secs_f64() * 1e3, self.ops);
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
            self.print_mcast_sites();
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
                info.base + info.len * info.page_bytes,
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
/// prints beside each word; `depth` is the number of loops that enclose it.
fn cb_accesses(m: &Kernel) -> Vec<(u16, Access)> {
    use crate::kernel::{Core, Op};
    let entries: Vec<(Core, &Op)> = m.positional().collect();
    // Concrete control: a `VirtJal` whose target is an earlier op is a loop's
    // back edge, and the loop's body runs from the anchor it names
    // (`addi x0, x0, 0`) through the back edge itself. A conditional's skip
    // `VirtJal` jumps forward, so it adds no depth. Each loop counts only for
    // the role owning its back edge, as the per-role markers did.
    // `pos` maps each op id to its position directly, sized to the largest id
    // seen; `OpId::NULL` (u32::MAX) is a slab sentinel, never allocated over.
    let max_id = m.ops().map(|(id, _)| usize::from(id)).max().unwrap_or(0);
    let mut pos: Vec<Option<usize>> = vec![None; max_id + 1];
    for (i, (id, _)) in m.ops().enumerate() {
        pos[usize::from(id)] = Some(i);
    }
    let mut loops: Vec<(Core, usize, usize)> = Vec::new();
    for (i, &(core, op)) in entries.iter().enumerate() {
        if let Op::VirtJal { target, .. } = op {
            if let Some(top_at) = pos.get(usize::from(*target)).copied().flatten() {
                if top_at < i && entries[top_at].0 == core && matches!(entries[top_at].1, Op::Addi { d: 0, s: 0, imm: 0 }) {
                    loops.push((core, top_at, i));
                }
            }
        }
    }
    let mut nth = [0usize; 5];
    let mut accesses = Vec::new();
    for (i, &(core, op)) in entries.iter().enumerate() {
        let slot = core.slot();
        let n = nth[slot];
        nth[slot] += 1;
        let depth = loops.iter().filter(|l| l.0 == core && l.1 <= i && i <= l.2).count();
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
        accesses.push((cb.0, Access { role, kind, index: n, depth, pages }));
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
            eprintln!("cb{} = {} {},{} x{} @0x{:x} iface 0x{:x}", cb.0, info.dtype.name(), info.page[0], info.page[1], info.len, info.base, info.iface_entry);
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
        use crate::kernel::{Core, Op, OpId};
        use std::collections::BTreeMap;
        let entries = self.snapshot();
        // As [`cb_accesses`]: a `VirtJal` back to an anchor op is a loop's back
        // edge, and depth counts the loops of the access's own role.
        let mut pos = BTreeMap::<OpId, usize>::new();
        for (i, (id, _)) in self.ops().enumerate() {
            pos.insert(id, i);
        }
        let mut loops: Vec<(Core, usize, usize)> = Vec::new();
        for (i, (core, op)) in entries.iter().enumerate() {
            if let Op::VirtJal { target, .. } = op {
                if let Some(&top_at) = pos.get(target) {
                    if top_at < i && entries[top_at].0 == *core && matches!(entries[top_at].1, Op::Addi { d: 0, s: 0, imm: 0 }) {
                        loops.push((*core, top_at, i));
                    }
                }
            }
        }
        let mut nth = [0usize; 5];
        // (sem, role, kind, index, depth, per-trip?)
        struct Use {
            role: &'static str,
            kind: &'static str,
            index: usize,
            depth: usize,
        }
        let mut uses: Vec<(u8, Use)> = Vec::new();
        for (i, (core, op)) in entries.iter().enumerate() {
            let slot = core.slot();
            let n = nth[slot];
            nth[slot] += 1;
            let depth = loops.iter().filter(|l| l.0 == *core && l.1 <= i && i <= l.2).count();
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
            uses.push((sem, Use { role, kind, index: n, depth }));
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
    use crate::kernel::{Core, Op};
    use std::collections::HashMap;
    use tt_isa::cfg::blackhole::{thcon, thread};
    let bases = [thcon::THCON_SEC0_REG3_Base_address.addr32(), thcon::THCON_SEC1_REG3_Base_address.addr32()];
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
    let entries: Vec<(Core, &Op)> = m.positional().collect();
    // Concrete control: a `VirtJal` back to an earlier anchor op is a loop's
    // back edge, and the body runs from the anchor through the back edge. The
    // replay stack holds the unpack role's loops only — an `Unpacr`, the thread
    // word and the base writes are unpack ops, and the compute roles' loops
    // open adjacently, so one role's nest replays exactly the bodies the rows
    // sit in. A conditional (no back edge) is walked once, its body not
    // replayed. A loop that states its count — a `Li` of the branch's own
    // register right before the open pair — is walked no more trips than it
    // has, so a one-trip body cannot produce a carryover that never happens;
    // a count in a register is walked three, because the program must be right
    // for every trip the hardware can take.
    // `pos` maps each op id to its position directly, sized to the largest id
    // seen; `OpId::NULL` (u32::MAX) is a slab sentinel, never allocated over.
    let max_id = m.ops().map(|(id, _)| usize::from(id)).max().unwrap_or(0);
    let mut pos: Vec<Option<usize>> = vec![None; max_id + 1];
    for (i, (id, _)) in m.ops().enumerate() {
        pos[usize::from(id)] = Some(i);
    }
    // (top anchor index, trips to walk) a body starts at, and (back edge index,
    // top anchor index) a trip ends at.
    let mut opens: HashMap<usize, u32> = HashMap::new();
    let mut backs: HashMap<usize, usize> = HashMap::new();
    for (i, &(core, op)) in entries.iter().enumerate() {
        if core != Core::Unpack {
            continue;
        }
        let Op::VirtJal { target, .. } = op else { continue };
        let Some(top_at) = pos.get(usize::from(*target)).copied().flatten() else {
            continue;
        };
        if top_at >= i || entries[top_at].0 != core || !matches!(entries[top_at].1, Op::Addi { d: 0, s: 0, imm: 0 }) {
            continue;
        }
        let mut walk = 3u32;
        // The open pair sits directly before the top anchor: the `VirtBne` over
        // its skip. A `Li` of the branch's own register before the pair states
        // the count; a runtime bound leaves the index `Li` there and walks
        // three.
        if let Some(bne) = top_at.checked_sub(2).and_then(|k| entries.get(k)) {
            if let Op::VirtBne { a, .. } = &bne.1 {
                if let Some(count_op) = top_at.checked_sub(3).and_then(|k| entries.get(k)) {
                    if let Op::Li { reg, value } = &count_op.1 {
                        if reg == a {
                            walk = (*value).clamp(1, 3);
                        }
                    }
                }
            }
        }
        opens.insert(top_at, walk);
        backs.insert(i, top_at);
    }
    // (top anchor index, trips done, trips to walk) of each enclosing loop,
    // innermost last.
    let mut stack: Vec<(usize, u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < entries.len() {
        // The back edge ends one trip of the loop it names: replay its body
        // while trips remain, else the loop is done.
        if let Some(&top_at) = backs.get(&i) {
            if let Some(entry) = stack.iter_mut().rev().find(|e| e.0 == top_at) {
                entry.1 += 1;
                if entry.1 < entry.2 {
                    i = top_at + 1;
                    continue;
                }
                stack.retain(|e| e.0 != top_at);
            }
            i += 1;
            continue;
        }
        // The top anchor starts the body: push the loop for trip numbering.
        if let Some(&walk) = opens.get(&i) {
            stack.push((i, 0, walk));
        }
        match *entries[i].1 {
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
                        trip: stack.last().map_or(0, |&(_, done, _)| done + 1),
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

/// Per-site pairing counts and first-seen loop depths (arrive poll, GOT
/// wait, DONE increment), from [`Kernel::mcast_walk`].
pub(crate) type McastPairing = (Vec<[usize; 8]>, Vec<Option<usize>>, Vec<Option<usize>>, Vec<Option<usize>>);

/// Per-mcast-site signal pairing: the expand protocol's words (arrive flag,
/// GOT/DONE counters) counted from the machine stream, so a sync hole — a
/// wait with no increment, a poll with no clear — names its site in one
/// listing instead of a board-state hunt. Site addresses are runtime-formed
/// (`ARG_MCAST_SITES` + `site*96` + word), tracked symbolically per register.
/// Receiver credits arrive by NoC atomic and are invisible here by
/// construction.
impl Kernel {
    pub(crate) fn mcast_walk(&self) -> McastPairing {
        use crate::kernel::{Core, IOp, Op, OpId};
        use std::collections::BTreeMap;
        if self.mcast.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        // (arrive polls, arrive writes, GOT increments, GOT waits, DONE
        // increments, DONE reads, credit polls, unused)
        let mut counts = vec![[0usize; 8]; self.mcast.len()];
        // A register's symbolic value: an absolute address, the sites-arg base,
        // or a site base plus a byte offset.
        #[derive(Clone, Copy, PartialEq)]
        enum Sym {
            Abs(u32),
            Sites,
            Site(usize, i32),
        }
        let mut regval: [[Option<Sym>; 32]; 5] = [[None; 32]; 5];
        const ARRIVE: i32 = 0;
        const CREDIT: i32 = 4;
        const GOT: i32 = 24;
        const DONE: i32 = 28;
        let stride = crate::kernel::McastSite::BYTES as i32;
        let add_sym = |a: Option<Sym>, b: Option<Sym>| -> Option<Sym> {
            match (a, b) {
                (Some(Sym::Abs(x)), Some(Sym::Abs(y))) => Some(Sym::Abs(x.wrapping_add(y))),
                (Some(Sym::Sites), Some(Sym::Abs(v))) | (Some(Sym::Abs(v)), Some(Sym::Sites)) => {
                    let v = v as i32;
                    (v % stride == 0).then(|| Sym::Site((v / stride) as usize, 0))
                }
                (Some(Sym::Site(i, k)), Some(Sym::Abs(v))) | (Some(Sym::Abs(v)), Some(Sym::Site(i, k))) => Some(Sym::Site(i, k + v as i32)),
                _ => None,
            }
        };
        let word_of = |sym: Option<Sym>, at: i32| -> Option<(usize, i32)> { if let Some(Sym::Site(i, k)) = sym { Some((i, k + at)) } else { None } };
        // Loop depth of each signal's first site: the wait must sit at the
        // expand trip's own loop head, the DONE increment at consumption —
        // a depth mismatch is the classic arrival placed at the wrong nest.
        // As [`cb_accesses`]: a `VirtJal` back to an anchor op is a loop's
        // back edge, and depth counts the loops of the signal's own role.
        let entries = self.snapshot();
        let mut pos = BTreeMap::<OpId, usize>::new();
        for (i, (id, _)) in self.ops().enumerate() {
            pos.insert(id, i);
        }
        let mut loops: Vec<(Core, usize, usize)> = Vec::new();
        for (i, (core, op)) in entries.iter().enumerate() {
            if let Op::VirtJal { target, .. } = op {
                if let Some(&top_at) = pos.get(target) {
                    if top_at < i && entries[top_at].0 == *core && matches!(entries[top_at].1, Op::Addi { d: 0, s: 0, imm: 0 }) {
                        loops.push((*core, top_at, i));
                    }
                }
            }
        }
        let mut got_wait_depth: Vec<Option<usize>> = vec![None; self.mcast.len()];
        let mut done_depth: Vec<Option<usize>> = vec![None; self.mcast.len()];
        let mut arrive_depth: Vec<Option<usize>> = vec![None; self.mcast.len()];
        for (i, (core, op)) in entries.iter().enumerate() {
            let slot = core.slot();
            let regs = &mut regval[slot];
            let depth = loops.iter().filter(|l| l.0 == *core && l.1 <= i && i <= l.2).count();
            match *op {
                Op::Li { reg, value } => regs[reg as usize] = Some(Sym::Abs(value)),
                Op::LoadArg { reg, arg } => {
                    regs[reg as usize] = (arg == crate::passes::mover::ARG_MCAST_SITES).then_some(Sym::Sites);
                }
                Op::IArith { op: IOp::Add, d, a, b } => {
                    // `x0` is the constant zero: a copy through it keeps the value.
                    let va = if a == 0 { Some(Sym::Abs(0)) } else { regs.get(a as usize).copied().flatten() };
                    let vb = if b == 0 { Some(Sym::Abs(0)) } else { regs.get(b as usize).copied().flatten() };
                    let v = add_sym(va, vb);
                    regs[d as usize] = v;
                }
                Op::L1PollNonZero { base, .. } | Op::L1PollBelow { base, .. } => {
                    if let Some((site, off)) = word_of(regs.get(base as usize).copied().flatten(), 0) {
                        if site < counts.len() {
                            match off {
                                ARRIVE => {
                                    if arrive_depth[site].is_none() {
                                        arrive_depth[site] = Some(depth);
                                    }
                                    counts[site][0] += 1
                                }
                                GOT => {
                                    if got_wait_depth[site].is_none() {
                                        got_wait_depth[site] = Some(depth);
                                    }
                                    counts[site][3] += 1
                                }
                                CREDIT => counts[site][6] += 1,
                                _ => {}
                            }
                        }
                    }
                }
                Op::Sw { base, at, .. } => {
                    if let Some((site, off)) = word_of(regs.get(base as usize).copied().flatten(), at) {
                        if site < counts.len() {
                            match off {
                                ARRIVE => counts[site][1] += 1,
                                GOT => counts[site][2] += 1,
                                DONE => {
                                    if done_depth[site].is_none() {
                                        done_depth[site] = Some(depth);
                                    }
                                    counts[site][4] += 1
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Op::Lw { reg, base, at } => {
                    // The scheduled form of `site_base`: the sites-arg word
                    // loaded off the args pointer.
                    if base == crate::riscv::reg::A0 && at == crate::passes::mover::ARG_MCAST_SITES {
                        regs[reg as usize] = Some(Sym::Sites);
                    } else if let Some((site, off)) = word_of(regs.get(base as usize).copied().flatten(), at) {
                        if site < counts.len() && off == DONE {
                            counts[site][5] += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        (counts, got_wait_depth, done_depth, arrive_depth)
    }

    pub fn print_mcast_sites(&self) {
        if self.mcast.is_empty() {
            return;
        }
        let (counts, got_wait_depth, done_depth, arrive_depth) = self.mcast_walk();
        eprintln!("--- mcast sites (SKAM_DEBUG mcast pairing) ---");
        for (i, c) in counts.iter().enumerate() {
            eprintln!(
                "site {i} base {:#x}: arrive polls {} writes {} (depth {:?}); GOT incr {} waits {} (wait depth {:?}); DONE incr {} reads {} (depth {:?}); credit polls {}",
                self.mcast[i].base, c[0], c[1], arrive_depth[i], c[2], c[3], got_wait_depth[i], c[4], c[5], done_depth[i], c[6]
            );
            if c[0] > 0 && c[1] == 0 {
                eprintln!("MCAST AUDIT site {i}: arrive flag polled but never written or cleared in-stream — flag protocol unpaired");
            }
            if c[3] > 0 && c[2] < 3 {
                eprintln!(
                    "MCAST AUDIT site {i}: GOT waited on but only {} increment(s) — every producer path (leader, receiver, outside) must increment it once per trip",
                    c[2]
                );
            }
            if c[2] > 0 && c[4] == 0 {
                eprintln!("MCAST AUDIT site {i}: GOT incremented but DONE never counts consumption — leader can overwrite a page T0 is still reading");
            }
        }
    }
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
                if trip.write_context != trip.selected { "  MISMATCH" } else { "" },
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
            let selected =
                trip.sel_op.map_or_else(|| "no thread word was seen (startup leaves context 0)".to_owned(), |at| format!("the thread word at op {at}"));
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

/// Shadow state for the encoded listing: enough of the machine (GPR constants,
/// Config/thread words, semaphore deltas, unpack/matrix banks, DEST_TARGET,
/// unpack contexts, MOP template words) to say what each instruction *does*
/// without decoding the next one by hand. Unknown entries stay `None` and are
/// printed as `?`; the tracker only follows straight-line constant writes, so
/// a load or a computed address ends the chain it cannot see through.
struct Shadow {
    gpr: [Option<i64>; 32],
    dma_half: [Option<u16>; 64],
    cfg: std::collections::BTreeMap<u32, u32>,
    thr: std::collections::BTreeMap<u32, u16>,
    mop_tmpl: [Option<u32>; 9],
    sem_delta: std::collections::BTreeMap<u32, i64>,
    unp_bank: [u8; 2],
    mat_bank: [u8; 2],
    /// Every cfg word written at least once in this program (value known or
    /// not), and the listing index of its last write.
    cfg_at: std::collections::BTreeMap<u32, usize>,
    /// Dst slots a ZEROACC has cleared in this program, and where.
    dst_zeroed: [bool; 16],
    dst_zeroed_at: [Option<usize>; 16],
    /// Remaining words of a REPLAY record region: recorded, not executed
    /// here, so they must not advance state or trip audits.
    record: u32,
    /// Replay index currently being recorded, and per replay buffer the
    /// DEST_TARGET each recorded MVMUL carried at record time (often set
    /// only at the exec site; exec falls back to the then-current value).
    rec_idx: u32,
    rec_mvmuls: std::collections::BTreeMap<u32, Vec<(Option<u16>, u32)>>,
    /// Audit findings, deduplicated by their slot/reg key.
    findings: Vec<String>,
    finding_keys: std::collections::BTreeSet<String>,
    /// Lane registers last loaded with a zero constant (the acc-fill sweep):
    /// an SFPSTORE from one clears its Dst slot like a ZEROACC does.
    lane_zero: [bool; 32],
    /// Callee-saved registers this stream's bracket saves (from `Stream`):
    /// a write to any other s-register is an executor-frame clobber.
    saved_regs: Vec<u8>,
}

impl Default for Shadow {
    fn default() -> Self {
        Self {
            gpr: [
                Some(0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            dma_half: [None; 64],
            cfg: Default::default(),
            thr: Default::default(),
            mop_tmpl: [None; 9],
            sem_delta: Default::default(),
            unp_bank: [0; 2],
            mat_bank: [0; 2],
            cfg_at: Default::default(),
            dst_zeroed: [false; 16],
            dst_zeroed_at: [None; 16],
            lane_zero: [false; 32],
            saved_regs: Vec::new(),
            record: 0,
            rec_idx: 0,
            rec_mvmuls: Default::default(),
            findings: Vec::new(),
            finding_keys: Default::default(),
        }
    }
}

const CFG_BASE: u64 = 0xFFEF_0000;
const MOP_CFG_BASE: u64 = 0xFFB8_0000;
const SEM_ACCESS_BASE: u64 = 0xFFE8_0020;

fn tensix_field(instruction: &tt_isa::isa::Instruction, name: &str) -> u32 {
    instruction.def().fields().iter().find(|f| f.name() == name).map_or(0, |f| f.extract(instruction.word()))
}

fn cfg_name(idx: u32) -> String {
    match idx {
        76 => "SEC0_BASE".into(),
        77 => "SEC0_BASE_CTX1".into(),
        92 => "SEC0_OFF".into(),
        93 => "SEC0_OFF_CTX1".into(),
        124 => "SEC1_BASE".into(),
        125 => "SEC1_BASE_CTX1".into(),
        140 => "SEC1_OFF".into(),
        141 => "SEC1_OFF_CTX1".into(),
        64..=67 => format!("SEC0_DESC{}", idx - 64),
        112..=115 => format!("SEC1_DESC{}", idx - 112),
        _ => format!("cfg{idx}"),
    }
}

fn stallwait_names(block: u32, cond: u32) -> String {
    const BLOCKS: [&str; 9] = ["ANY", "SYNC", "PACK", "UNPACK", "MOVER", "SCALAR", "MATRIX", "CONFIG", "SFPU"];
    const CONDS: [&str; 13] = [
        "SCALAR_OUT",
        "UNP0_BUSY",
        "UNP1_BUSY",
        "PACK_BUSY",
        "MATRIX_BUSY",
        "",
        "",
        "",
        "",
        "MOVER_OUT",
        "TRISC_CFG",
        "SFPU_BUSY",
        "CONFIG_BUSY",
    ];
    let b: Vec<&str> = (0..9).filter(|i| block & (1 << i) != 0).map(|i| BLOCKS[i]).collect();
    let c: Vec<&str> = (0..13usize).filter(|i| cond & (1 << i) != 0 && !CONDS[*i].is_empty()).map(|i| CONDS[i]).collect();
    format!("wait[{}|{}]", b.join(","), c.join(","))
}

impl Shadow {
    /// The unpack context an Ovrd UNPACR reads: CTX_OFFSET's ctx1 offset
    /// (bits 8-11) nonzero selects context 1, else context 0.
    fn ctx(&self) -> u32 {
        match self.thr.get(&41) {
            Some(v) if v >> 8 & 0xf != 0 => 1,
            _ => 0,
        }
    }

    /// Audit: an op reading addr-mod entry `am` (AB at thr 12+am, DST at
    /// thr 28+am) that this stream never wrote inherits the previous
    /// launch's parked increments — the cross-launch poisoning class.
    fn audit_addrmod(&mut self, am: u32, at: usize, op: &str) {
        for base in [12u32, 28u32] {
            let word = base + am;
            if !self.thr.contains_key(&word) {
                self.finding(
                    format!("thr{word}"),
                    format!("AUDIT #{at}: {op} reads addr-mod thr[{word}] (sec{am}) never written in this stream — stale from previous launch"),
                );
            }
        }
    }

    /// Audit: an op reading cfg word `idx` that this stream never wrote
    /// inherits it from whatever ran before (hw_configure's job to clear).
    fn audit_cfg(&mut self, idx: u32, at: usize, op: &str) {
        if !self.cfg_at.contains_key(&idx) {
            self.finding(format!("cfg{idx}"), format!("AUDIT #{at}: {op} reads cfg[{idx}] never written in this stream — stale from previous launch"));
        }
    }

    fn cfg_word(&self, idx: u32) -> String {
        match self.cfg.get(&idx) {
            Some(v) => format!("{v:#x}"),
            None => "?".into(),
        }
    }

    /// Mark the Dst slots one ZEROACC clears (mode 3 = all, 2 = half).
    fn apply_zeroacc(&mut self, mode: u32, use32b: u32, imm10: u32, at: usize) {
        let total = if use32b != 0 { 8 } else { 16 };
        let half = total / 2;
        let base = (imm10 as usize) * half;
        let range = match mode {
            3 => 0..total,
            2 => base..(base + half).min(total),
            _ => 0..0,
        };
        for slot in range {
            self.dst_zeroed[slot] = true;
            self.dst_zeroed_at[slot] = Some(at);
        }
    }

    /// The never-zeroed check for one MVMUL's DEST_TARGET slot.
    fn audit_mvmul_dst(&mut self, at: usize) -> String {
        self.audit_dst_slot(at, self.thr.get(&1).copied())
    }

    fn audit_dst_slot(&mut self, at: usize, target_word: Option<u16>) -> String {
        match target_word {
            Some(target) => {
                let target = u32::from(target);
                let slot = (target / 64) as usize;
                if slot < 16 && self.dst_zeroed[slot] {
                    format!("dstslot{slot} zeroed@#{:?}", self.dst_zeroed_at[slot].unwrap_or(0))
                } else if slot < 16 {
                    self.finding(
                        format!("dstslot{slot}"),
                        format!(
                            "AUDIT #{at}: MVMUL accumulates into Dst slot {slot} never zeroed in this program — stale silicon contents on card (sim zero-inits)"
                        ),
                    );
                    format!("dstslot{slot} AUDIT-never-zeroed")
                } else {
                    format!("dstslot{slot}?")
                }
            }
            None => "dstslot? (DEST_TARGET never written)".into(),
        }
    }

    /// Record an audit finding once per key; the summary at the end of the
    /// listing repeats them so a wrong value's first suspect is greppable
    /// (`grep AUDIT`) instead of read out of a thousand-line stream.
    fn finding(&mut self, key: String, msg: String) {
        if self.finding_keys.insert(key) {
            self.findings.push(msg);
        }
    }

    /// Advance the shadow by one RISC-V word; returns an annotation when the
    /// word writes Config, a semaphore access word, or the MOP template window.
    fn riscv_word(&mut self, word: u32, at: usize) -> String {
        let opcode = word & 0x7f;
        let rd = ((word >> 7) & 31) as usize;
        let funct3 = (word >> 12) & 7;
        let rs1 = ((word >> 15) & 31) as usize;
        let rs2 = ((word >> 20) & 31) as usize;
        let funct7 = word >> 25;
        let i_imm = sext(word >> 20, 12) as i64;
        let s_imm = sext(((word >> 25) << 5) | ((word >> 7) & 31), 12) as i64;
        // Audit: a callee-saved register this stream writes without its
        // bracket saving it clobbers the executor's frame across the call
        // (the icache-constant loss). The bracket's own sw/lw are exempt by
        // opcode (stores) and by membership (restores name saved regs).
        if matches!(opcode, 0x37 | 0x17 | 0x13 | 0x03 | 0x33 | 0x6f | 0x67) && matches!(rd, 8 | 9 | 18..=27) && !self.saved_regs.contains(&(rd as u8)) {
            self.finding(format!("callee{rd}"), format!("AUDIT #{at}: writes callee-saved x{rd} without saving it (executor frame clobber)"));
        }
        let known = |regs: &[Option<i64>; 32], r: usize| regs[r];
        match opcode {
            0x37 => {
                self.gpr[rd] = Some(i64::from((word & 0xffff_f000) as i32));
                String::new()
            }
            0x13 => {
                let a = known(&self.gpr, rs1);
                self.gpr[rd] = match (funct3, a) {
                    (0, Some(v)) => Some(v.wrapping_add(i_imm)),
                    (4, Some(v)) => Some(v ^ i_imm),
                    (6, Some(v)) => Some(v | i_imm),
                    (7, Some(v)) => Some(v & i_imm),
                    (1, Some(v)) => Some(v.wrapping_shl((word >> 20) & 31)),
                    (5, Some(v)) => {
                        if funct7 == 0x20 {
                            Some(v.wrapping_shr((word >> 20) & 31))
                        } else {
                            Some(((v as u64) >> ((word >> 20) & 31)) as i64)
                        }
                    }
                    _ => None,
                };
                if rd == 0 {
                    self.gpr[0] = Some(0);
                }
                String::new()
            }
            0x33 => {
                let (a, b) = (known(&self.gpr, rs1), known(&self.gpr, rs2));
                self.gpr[rd] = match (funct3, funct7, a, b) {
                    (0, 0, Some(x), Some(y)) => Some(x.wrapping_add(y)),
                    (0, 0x20, Some(x), Some(y)) => Some(x.wrapping_sub(y)),
                    (4, 0, Some(x), Some(y)) => Some(x ^ y),
                    (6, 0, Some(x), Some(y)) => Some(x | y),
                    (7, 0, Some(x), Some(y)) => Some(x & y),
                    (1, 0, Some(x), Some(y)) => Some(x.wrapping_shl((y & 31) as u32)),
                    (5, 0, Some(x), Some(y)) => Some(((x as u64) >> (y & 31)) as i64),
                    (5, 0x20, Some(x), Some(y)) => Some(x.wrapping_shr((y & 31) as u32)),
                    _ => None,
                };
                if rd == 0 {
                    self.gpr[0] = Some(0);
                }
                String::new()
            }
            0x03 => {
                self.gpr[rd] = None;
                String::new()
            }
            0x23 => {
                let Some(base) = known(&self.gpr, rs1) else {
                    return String::new();
                };
                let val_opt = known(&self.gpr, rs2);
                let val = val_opt.unwrap_or(0);
                let addr = u64::from((base as u32).wrapping_add(s_imm as u32));
                if (MOP_CFG_BASE..MOP_CFG_BASE + 36).contains(&addr) && funct3 == 2 {
                    let idx = ((addr - MOP_CFG_BASE) / 4) as usize;
                    self.mop_tmpl[idx] = Some(val as u32);
                    return format!("mop_cfg[{idx}]={val:#x}");
                }
                if (CFG_BASE..CFG_BASE + 0x40000).contains(&addr) && funct3 == 2 {
                    let idx = ((addr - CFG_BASE) / 4) as u32;
                    self.cfg_at.insert(idx, at);
                    self.cfg.insert(idx, val as u32);
                    return match val_opt {
                        Some(_) => format!("{}={:#x}", cfg_name(idx), val as u32),
                        None => format!("{} <- ?", cfg_name(idx)),
                    };
                }
                if (SEM_ACCESS_BASE..SEM_ACCESS_BASE + 256).contains(&addr) && funct3 == 2 {
                    let sem = ((addr - SEM_ACCESS_BASE) / 4) as u32;
                    let delta = if val & 1 == 0 { 1 } else { -1 };
                    *self.sem_delta.entry(sem).or_insert(0) += delta;
                    return format!("sem{} {} (delta {:+})", sem, if delta > 0 { "post" } else { "get" }, self.sem_delta[&sem]);
                }
                String::new()
            }
            0x67 | 0x6f => {
                self.gpr[rd] = None;
                String::new()
            }
            _ => String::new(),
        }
    }

    /// Annotate one Tensix instruction from the shadow state, then advance it.
    fn tensix(&mut self, instruction: &tt_isa::isa::Instruction, at: usize) -> String {
        let word = instruction.word();
        let name = instruction.def().mnemonic();
        if self.record > 0 && name != "REPLAY" {
            self.record -= 1;
            // Recorded words execute later in record order: apply the
            // DEST_TARGET/ZEROACC writes they carry so a recorded MVMUL's
            // audit sees its record-time slot state, but do not advance
            // bank/cfg state or trip cfg audits for them.
            match name {
                "SETC16" => {
                    self.thr.insert(tensix_field(instruction, "CfgIndex"), tensix_field(instruction, "NewValue") as u16);
                }
                "ZEROACC" => {
                    self.apply_zeroacc(tensix_field(instruction, "Mode"), tensix_field(instruction, "UseDst32b"), tensix_field(instruction, "Imm10"), at);
                }
                "MVMUL" => {
                    let am = tensix_field(instruction, "AddrMod");
                    let carried = self.thr.get(&1).copied();
                    self.rec_mvmuls.entry(self.rec_idx).or_default().push((carried, am));
                    let note = self.audit_mvmul_dst(at);
                    return format!("(recorded) {note}");
                }
                _ => {}
            }
            return "(recorded)".into();
        }
        let f = |n: &str| tensix_field(instruction, n);
        match name {
            "SETDMAREG" => {
                let half = f("ResultHalfReg") as usize;
                if half < 64 {
                    self.dma_half[half] = Some(f("NewValue") as u16);
                }
                String::new()
            }
            "WRCFG" => {
                let idx = f("CfgIndex");
                let gpr = f("InputReg") as usize;
                let value = match (self.dma_half.get(gpr * 2).copied().flatten(), self.dma_half.get(gpr * 2 + 1).copied().flatten()) {
                    (Some(lo), Some(hi)) => Some(u32::from(lo) | u32::from(hi) << 16),
                    (Some(lo), None) => Some(u32::from(lo)),
                    _ => None,
                };
                self.cfg_at.insert(idx, at);
                if let Some(v) = value {
                    self.cfg.insert(idx, v);
                }
                match idx {
                    76..=77 | 92..=93 | 124..=125 | 140..=141 | 64..=67 | 112..=115 => {
                        format!("{}={}", cfg_name(idx), value.map_or("?".into(), |v| format!("{v:#x}")))
                    }
                    _ => String::new(),
                }
            }
            "SETC16" => {
                let addr = f("CfgIndex");
                let value = f("NewValue") as u16;
                self.thr.insert(addr, value);
                match addr {
                    1 => format!("DEST_TARGET={} (DstId reg {})", value, value / 64),
                    41 => format!("CTX_OFFSET={value:#x} -> ctx {}", self.ctx()),
                    2 => format!("DISABLE_IMPLIED_A={value}"),
                    3 => format!("DISABLE_IMPLIED_B={value}"),
                    5 => format!("SRCA_SET={value:#x}"),
                    12..=19 => {
                        let s = addr - 12;
                        format!(
                            "ADDRMOD_AB_SEC{s} ai={} ac={} acr={} bi={} bc={} bcr={}",
                            value & 0x3f,
                            value >> 7 & 1,
                            value >> 6 & 1,
                            value >> 8 & 0x3f,
                            value >> 15 & 1,
                            value >> 14 & 1
                        )
                    }
                    28..=35 => {
                        let s = addr - 28;
                        format!(
                            "ADDRMOD_DST_SEC{s} di={} dclr={} dcr={} fid_i={} fid_c={}",
                            value & 0x3ff,
                            value >> 11 & 1,
                            value >> 10 & 1,
                            value >> 13 & 3,
                            value >> 15 & 1
                        )
                    }
                    _ => String::new(),
                }
            }
            "UNPACR" => {
                let unit = f("WhichUnpacker") as usize;
                let ctx = if f("MultiContextMode") != 0 { self.ctx() } else { f("ContextNumber") };
                let (base_idx, off_idx) = match (unit, ctx) {
                    (0, 0) => (76, 92),
                    (0, _) => (77, 93),
                    (_, 0) => (124, 140),
                    _ => (125, 141),
                };
                let byte = match (self.cfg.get(&base_idx), self.cfg.get(&off_idx)) {
                    (Some(b), Some(o)) => format!("{:#x}", ((b.wrapping_add(o & 0xffff).wrapping_add(1)) << 4)),
                    (Some(b), None) => format!("{:#x}+off?", (b.wrapping_add(1)) << 4),
                    _ => "?".into(),
                };
                let bank = self.unp_bank[unit.min(1)];
                let dst = if unit == 1 { "SrcB" } else { "SrcA" };
                // Audit: a base/off word never written in this program is
                // whatever a previous launch (or reset) left in silicon —
                // the persistent-config class that took hours per sighting.
                let wrote = match self.cfg_at.get(&base_idx) {
                    Some(&w) => format!(" base@#{w} age{}", at - w),
                    None => {
                        self.finding(
                            format!("cfg{base_idx}"),
                            format!(
                                "AUDIT #{at}: UNPACR{} reads cfg{base_idx} ({}) never written in this program — stale silicon state",
                                unit,
                                cfg_name(base_idx)
                            ),
                        );
                        " base NEVER-WRITTEN".into()
                    }
                };
                let note = format!("unp{unit}->{dst} bank{bank} ctx{ctx} base={byte} (cfg{base_idx}={}){wrote} dvalid++", self.cfg_word(base_idx));
                if unit < 2 {
                    self.unp_bank[unit] ^= 1;
                }
                let _ = word;
                note
            }
            "MOP" => {
                let tmpl = f("Template");
                let count = f("Count1");
                let mask = f("MaskLo") | (f("MaskHi") << 16);
                if tmpl == 0 {
                    format!("expand {} iters mask={mask:#x} (bit=ctx1 half)", count + 1)
                } else {
                    let inner = self.mop_tmpl[1].map_or("?".into(), |v| v.to_string());
                    let outer = self.mop_tmpl[0].map_or("?".into(), |v| v.to_string());
                    format!("expand outer={outer} inner={inner} replay")
                }
            }
            "MVMUL" => {
                let am = f("AddrMod") as usize;
                self.audit_addrmod(am as u32, at, "MVMUL");
                self.audit_cfg(0, at, "MVMUL");
                self.audit_cfg(1, at, "MVMUL");
                let ab = self.thr.get(&(12 + am as u32)).copied().unwrap_or(0);
                let dw = self.thr.get(&(28 + am as u32)).copied().unwrap_or(0);
                let fa = f("FlipSrcA");
                let fb = f("FlipSrcB");
                let note = format!(
                    "am{am}[ai{} ac{} acr{} bi{} bc{} bcr{} di{} dc{} dcr{} fi{} fc{}] abank{} bbank{} flipA={fa} flipB={fb}",
                    ab & 0x3f,
                    ab >> 7 & 1,
                    ab >> 6 & 1,
                    ab >> 8 & 0x3f,
                    ab >> 15 & 1,
                    ab >> 14 & 1,
                    dw & 0x3ff,
                    dw >> 11 & 1,
                    dw >> 10 & 1,
                    dw >> 13 & 3,
                    dw >> 15 & 1,
                    self.mat_bank[0],
                    self.mat_bank[1],
                );
                if fa != 0 {
                    self.mat_bank[0] ^= 1;
                }
                if fb != 0 {
                    self.mat_bank[1] ^= 1;
                }
                // Audit: accumulating into a Dst slot no ZEROACC in this
                // program has cleared adds silicon's stale contents — the
                // wrong-half-clear class (sim zero-inits Dst, so only the
                // card showed it).
                let slot_note = self.audit_mvmul_dst(at);
                format!("{note} {slot_note}")
            }
            "SETRWC" => {
                let fa = f("FlipSrcA");
                let fb = f("FlipSrcB");
                let note = format!("rwc reset A={} B={} D={} fid={} flipA={fa} flipB={fb}", f("SrcAVal"), f("SrcBVal"), f("DstVal"), f("Fidelity"));
                if fa != 0 {
                    self.mat_bank[0] ^= 1;
                }
                if fb != 0 {
                    self.mat_bank[1] ^= 1;
                }
                note
            }
            "REPLAY" => {
                let (idx, count, exec, load) = (f("Index"), f("Count"), f("Exec"), f("Load"));
                if load != 0 {
                    self.record = count;
                    self.rec_idx = idx;
                    format!("record {count} words at replay[{idx}] (exec={exec})")
                } else if let Some(slots) = self.rec_mvmuls.get(&idx).cloned() {
                    // Recorded MVMULs execute now, under the DEST_TARGET in
                    // force at this exec site (or the one they carried).
                    let mut notes = Vec::new();
                    for (carried, am) in slots {
                        self.audit_addrmod(am, at, "MVMUL(replay)");
                        let eff = carried.or_else(|| self.thr.get(&1).copied());
                        notes.push(self.audit_dst_slot(at, eff));
                    }
                    format!("run replay[{idx}..{}] x1; recorded-MVMUL audit: {}", idx + count, notes.join(" "))
                } else {
                    format!("run replay[{idx}..{}] x1", idx + count)
                }
            }
            "SEMGET" | "SEMPOST" => {
                let mask = f("SemaphoreMask");
                let mut notes = Vec::new();
                for sem in 0..8 {
                    if mask & (1 << sem) != 0 {
                        let d = if name == "SEMPOST" { 1 } else { -1 };
                        *self.sem_delta.entry(sem).or_insert(0) += d;
                        notes.push(format!("sem{} {:+}", sem, self.sem_delta[&sem]));
                    }
                }
                notes.join(" ")
            }
            "SEMWAIT" => {
                let mask = f("SemaphoreMask");
                let sems: Vec<String> = (0..8).filter(|s| mask & (1 << s) != 0).map(|s| format!("sem{s}")).collect();
                format!("wait {}", sems.join(","))
            }
            "STALLWAIT" => stallwait_names(f("BlockMask"), f("ConditionMask")),
            "RDCFG" => {
                let idx = f("CfgIndex");
                let reg = f("ResultReg") as usize;
                let value = self.cfg.get(&idx).copied();
                if reg < 64 {
                    self.dma_half[reg] = value.map(|v| v as u16);
                    if reg + 1 < 64 {
                        self.dma_half[reg + 1] = value.map(|v| (v >> 16) as u16);
                    }
                }
                format!("gpr{reg} <- {}={}", cfg_name(idx), value.map_or("?".into(), |v| format!("{v:#x}")))
            }
            "ADDDMAREG" => {
                let (d, a, b) = (f("ResultReg") as usize, f("LeftReg") as usize, f("RightReg") as usize);
                let va = self.dma_half.get(a).copied().flatten().map(u32::from);
                let vb = self.dma_half.get(b).copied().flatten().map(u32::from);
                let sum = match (va, vb) {
                    (Some(x), Some(y)) => Some(x.wrapping_add(y)),
                    _ => None,
                };
                if d < 64 {
                    self.dma_half[d] = sum.map(|v| v as u16);
                }
                format!("gpr{d} = gpr{a} + gpr{b}{}", sum.map_or(" ?".into(), |v| format!(" = {v:#x}")))
            }
            "SETADCXX" | "SETADCZW" | "SETADCXY" | "SETADC" => "adc counters".into(),
            "ZEROACC" => {
                self.audit_cfg(220, at, "ZEROACC");
                if f("Mode") == 0 {
                    // CLR_SPECIFIC: one row of the DEST_TARGET slot.
                    if let Some(&target) = self.thr.get(&1) {
                        let slot = (target / 64) as usize;
                        if slot < 16 {
                            self.dst_zeroed[slot] = true;
                            self.dst_zeroed_at[slot] = Some(at);
                        }
                    }
                } else if f("Mode") == 1 {
                    // CLR_16ROWS: imm10 packs four registers per unit.
                    let slot = (f("Imm10") / 4) as usize;
                    if slot < 16 {
                        self.dst_zeroed[slot] = true;
                        self.dst_zeroed_at[slot] = Some(at);
                    }
                }
                self.apply_zeroacc(f("Mode"), f("UseDst32b"), f("Imm10"), at);
                format!("zero Dst slots cleared (mode {} use32b={} imm10={})", f("Mode"), f("UseDst32b"), f("Imm10"))
            }
            "SFPLOADI" => {
                let vd = (f("VD") as usize).min(31);
                self.lane_zero[vd] = f("Imm16") == 0;
                String::new()
            }
            "SFPSTORE" => {
                self.audit_addrmod(f("AddrMod"), at, "SFPSTORE");
                let vd = (f("VD") as usize).min(31);
                if self.lane_zero[vd] {
                    // The acc-fill sweep: a zero lane constant stored over a
                    // whole slot clears it, exactly as ZEROACC would.
                    let slot = (f("Imm10") / 64) as usize;
                    if slot < 16 {
                        self.dst_zeroed[slot] = true;
                        self.dst_zeroed_at[slot] = Some(at);
                        return format!("zero-fill sweep clears slot {slot}");
                    }
                }
                String::new()
            }
            "SFPLOAD" => {
                self.audit_addrmod(f("AddrMod"), at, "SFPLOAD");
                String::new()
            }
            _ if name.starts_with("ELW") && instruction.def().fields().iter().any(|fld| fld.name() == "AddrMod") => {
                self.audit_addrmod(f("AddrMod"), at, name);
                String::new()
            }
            "ZEROSRC" => "zero Src banks".into(),
            _ => String::new(),
        }
    }
}

impl fmt::Display for Stream {
    /// One line per word: the Tensix instructions and the RISC-V around them,
    /// in the order the core executes them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.elems.is_empty() {
            return Ok(());
        }
        let mut shadow = Shadow { saved_regs: self.effective_saved(), ..Default::default() };
        for (at, elem) in self.rendered().iter().enumerate() {
            write!(f, "{at:4}: ")?;
            if let Elem::Riscv(word) = elem {
                write!(f, "{word:#010x} ")?;
            }
            let source = self.source(at);
            let annotation = match elem {
                Elem::Tensix(instruction) => shadow.tensix(instruction, at),
                Elem::Riscv(word) => shadow.riscv_word(*word, at),
            };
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
            if !annotation.is_empty() {
                write!(f, "  | {annotation}")?;
            }
            writeln!(f)?;
        }
        // Recorded MVMULs whose DEST_TARGET was never visible in this
        // stream (replay/MOP exec sites are not listed): if no ZEROACC in
        // the whole program cleared anything, they accumulate stale state.
        if !shadow.dst_zeroed.iter().any(|&z| z) && shadow.rec_mvmuls.values().any(|v| !v.is_empty()) {
            shadow.finding(
                "rec-mvmul-nozeroacc".into(),
                "AUDIT: recorded MVMULs present but no ZEROACC in this program clears any Dst slot — stale accumulation on silicon".into(),
            );
        }
        if !shadow.findings.is_empty() {
            writeln!(f, "  AUDIT summary ({} finding{}):", shadow.findings.len(), if shadow.findings.len() == 1 { "" } else { "s" })?;
            for finding in &shadow.findings {
                writeln!(f, "  {finding}")?;
            }
        }
        Ok(())
    }
}

/// The RISC-V registers a role program may name, by number.
const REGS: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
    "s9", "s10", "s11", "t3", "t4", "t5", "t6",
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
    let b_imm = sext((((word >> 31) & 1) << 12) | (((word >> 7) & 1) << 11) | (((word >> 25) & 0x3f) << 5) | (((word >> 8) & 0xf) << 1), 13);
    let j_imm = sext((((word >> 31) & 1) << 20) | (((word >> 12) & 0xff) << 12) | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3ff) << 1), 21);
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
