// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The runtime: a device, DRAM buffers, host transfers, and a launch.
//!
//! A launch is one dispatch: RISCV B starts the reader (on B), the writer (on
//! NC) and the three compute cores together, then joins them, and the host waits
//! for B. That is tt-metal's shape -- BRISC runs the reader, NCRISC the writer,
//! the TRISCs the compute, all from one launch message -- and it is what lets
//! the movers overlap the compute instead of running before and after it.
//!
//! The reader and the writer use opposite NoCs (tt-metal's `brisc_noc_id = 1 -
//! ncrisc's`), so each is handed its own arguments array: a DRAM address in an
//! argument names that NoC's endpoint of the channel.
//!
//! Every core has a launch message (`mailbox::launch::Mailbox`): the program's
//! address in the kernel config block (`l1::KERNEL_CONFIG`), its length, the
//! arguments base and a
//! generation. A program is placed once and later launches only name it; the
//! resident executor on the core runs the generation it sees
//! (tt-metal's launch message and kernel-text offset).

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::compile::Module;
use crate::device::Device;
use crate::status::ttStatus;
use tt_isa::arch::blackhole::dram::CHANNEL_BYTES;
use tt_isa::arch::blackhole::mailbox;
use tt_isa::arch::blackhole::noc::NocCoord;
use tt_isa::arch::blackhole::noc::niu::Niu;
use tt_isa::arch::quasar::mailbox as quasar_mailbox;
use tt_isa::tensix::Core;

/// The one open device, if [`init`] has been called.
static DEVICE: Mutex<Option<Device>> = Mutex::new(None);

/// Is the event-level debug output enabled (`SKAM_DEBUG>=1`)?
pub fn debug_enabled() -> bool {
    crate::passes::debug::debug_at(crate::passes::debug::DEBUG_EVENTS)
}

/// Is per-phase launch timing on (`SKAM_LAUNCH_TIMING`)? Read once: the launch
/// path must not scan the environment per launch, and every phase below is a
/// branch on this before it takes a clock reading.
pub fn launch_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SKAM_LAUNCH_TIMING").is_some())
}

/// Is the firmware's timestamper event trace on (`SKAM_TRACE`)? The firmware
/// has always emitted per-role START/PUSHED/RETIRED and per-entry mover
/// events into the tile timestamper when its mailbox `trace` word is set;
/// until this, nothing configured the timestamper's buffer or set that word,
/// so every event was dropped and latency questions were argued from sim
/// traces and guesses. Read once.
pub fn trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SKAM_TRACE").is_some())
}

// The debug timestamper's registers (`TensixTile/DebugTimestamper.md`;
// metalium-rs `tt_isa::tensix::timestamper`, the published tt-isa 0.3.0 this
// crate builds against does not carry the module). Buffer 0 only; buffer 1
// stays disabled so a full buffer 0 is an overflow, not a silent switch.
const TS_CNTL: u64 = 0xFFB1_2200;
const TS_STATUS: u64 = 0xFFB1_2204;
const TS_WALL_L: u64 = 0xFFB1_21F0;
const TS_BUF0_START: u64 = 0xFFB1_2208;
const TS_BUF0_END: u64 = 0xFFB1_220C;
const TS_EVENT_BYTES: u64 = 16;

/// Point every tile's timestamper stream at the mailbox trace buffer and
/// start it empty (metalium-rs `configure_trace`, transcribed): pulse the
/// sticky reset, name buffer 0's units, clear full+overflow with a status
/// write (which also zeroes the write position), then release with buffer 0
/// alone valid. Silicon only: ttsim does not model the register aperture and
/// a store it does not model is fatal there (`firmware/src/corpus.rs`).
fn configure_trace(device: &mut Device, tiles: &[((u32, u32), NocCoord)]) -> Result<(), ttStatus> {
    if device.is_simulated() {
        return Ok(());
    }
    let buffer = mailbox::TRACE_BUFFER;
    let bytes = mailbox::TRACE_BUFFER_BYTES;
    for &(_, tile) in tiles {
        device.select(tile);
        device.write32(TS_CNTL, 1 << 31)?;
        device.write32(TS_BUF0_START, (buffer / 16) as u32)?;
        device.write32(TS_BUF0_END, ((buffer + bytes) / 16 - 1) as u32)?;
        device.write32(TS_STATUS, (1 << 0) | (1 << 4))?;
        device.write32(TS_CNTL, 1)?;
        // The movers trace only when their own mailbox word says so
        // (`firmware/src/mover.rs` `run_entries`); the role runners read the
        // launch mailbox's `trace` word (`stage_at`).
        device.write32(tt_isa::arch::blackhole::dm::Mover::B.at(tt_isa::arch::blackhole::dm::TRACE), 1)?;
        device.write32(tt_isa::arch::blackhole::dm::Mover::NC.at(tt_isa::arch::blackhole::dm::TRACE), 1)?;
        // B's and NC's own launch mailboxes carry the reader/writer programs'
        // START/RETIRED pair; `stage_at` sets only T0-T2's.
        device.write32(mailbox::launch::Mailbox::b().trace(), 1)?;
        device.write32(mailbox::launch::Mailbox::nc().trace(), 1)?;
    }
    Ok(())
}

/// Zero a tile's timestamper write position and its full+overflow flags
/// (a status write with bit 0, `configure_trace`). Called at the end of a dump,
/// with the tile selected, so the next launch's dump is that launch alone.
fn clear_trace(device: &mut Device) -> Result<(), ttStatus> {
    device.write32(TS_STATUS, (1 << 0) | (1 << 4))
}

/// Read one tile's timestamper events after a completed launch and print the
/// latency accounting: per-role START->PUSHED (firmware push), PUSHED->
/// RETIRED (compute execution), the mover's entry durations aggregated by op
/// kind (the detail of ENTRY_BEGIN), KICK->ROLES_DONE spans, gap between
/// mover lists, and any THROTTLE wait total. One tile carries the whole
/// chain: its three role runners and its mover share the one stream.
fn dump_trace(device: &mut Device, tile: NocCoord) -> Result<(), ttStatus> {
    if device.is_simulated() {
        return Ok(());
    }
    device.select(tile);
    // The callers dump after every launch, so this dump is cleared at its end
    // (`clear_trace`); a dump therefore reads exactly the launch that just
    // finished, not every launch since the stream was configured.
    let status = device.read32(TS_STATUS)?;
    eprintln!(
        "[trace] tile ({}, {}): cntl {:#010x} status {status:#010x} buf0 {:#x}..{:#x} buffer {:#x}",
        tile.x(),
        tile.y(),
        device.read32(TS_CNTL).unwrap_or(0xdead_beef),
        device.read32(TS_BUF0_START).unwrap_or(0xdead_beef),
        device.read32(TS_BUF0_END).unwrap_or(0xdead_beef),
        mailbox::TRACE_BUFFER,
    );
    if status & (1 << 4) != 0 {
        eprintln!("[trace] tile ({}, {}): timestamper OVERFLOWED, events dropped", tile.x(), tile.y());
        return clear_trace(device);
    }
    for thread in 0..3u32 {
        let mb = mailbox::launch::Mailbox::of(thread);
        eprintln!("[trace]   T{thread} mailbox trace word = {}", device.read32(mb.trace()).unwrap_or(0xdead_beef));
    }
    let n = (status >> 14) as usize;
    if n == 0 {
        eprintln!("[trace] tile ({}, {}): no events (mailbox trace word unset?)", tile.x(), tile.y());
        return clear_trace(device);
    }
    let mut bytes = vec![0u8; n * TS_EVENT_BYTES as usize];
    device.read_tile_bytes(tile, mailbox::TRACE_BUFFER, &mut bytes)?;
    let word = |e: &[u8], i: usize| u32::from_le_bytes([e[i], e[i + 1], e[i + 2], e[i + 3]]);
    let mut events: Vec<(u32, u64)> = bytes
        .chunks_exact(TS_EVENT_BYTES as usize)
        .filter(|e| word(e, 0) != 0)
        .map(|e| (word(e, 0) >> 3, u64::from(word(e, 4)) | (u64::from(word(e, 8)) << 32)))
        .collect();
    events.sort_by_key(|&(_, cyc)| cyc);
    // The launch's attribution, which is the answer the raw events only spell
    // out: the dispatcher's phase marks (source 5, `firmware/src/corpus.rs`
    // `DISPATCH_PHASE_*`) partition the launch into fan-out, roles and join;
    // then each role's loop trips (`SKAM_TIMELINE`, sources 6..10). A dump is
    // one launch (`clear_trace`). Raw events are the `SKAM_TRACE=2` detail.
    let level: u32 = std::env::var("SKAM_TRACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1);
    if let (Some(&(_, first)), Some(&(_, last))) = (events.first(), events.last()) {
        let total = last.saturating_sub(first);
        // The tile clock is AICLK; the host read the wall clock across the
        // await (`SKAM_LAUNCH_TIMING`) and a launch's ticks/µs is that clock.
        eprintln!("[trace] tile ({}, {}): {} events, span {total} ticks", tile.x(), tile.y(), events.len());
    }
    // Phase deltas: consecutive source-5 events, named.
    let phase = |ev: u32| match ev {
        1 => "START",
        2 => "FANOUT",
        3 => "IFACE",
        4 => "SETUP",
        5 => "RELEASED",
        6 => "JOINED",
        7 => "WORKERS",
        8 => "DONE",
        _ => "?",
    };
    let marks: Vec<(u32, u64)> = events.iter().filter(|(t, _)| mailbox::trace::split(*t).0 == 5).map(|&(t, c)| (mailbox::trace::split(t).1, c)).collect();
    for w in marks.windows(2) {
        let (ev, start) = w[0];
        let dt = w[1].1.saturating_sub(start);
        let tag = match ev {
            2 => "fan-out: arg blocks drained once, generation posted",
            5 => "roles: release -> retire",
            7 => "join: posted worker reports counted by the completion register",
            _ => "",
        };
        eprintln!("[trace]   phase {:<9} {:>7} ticks  {tag}", phase(ev), dt);
    }
    // Per-role loop-trip stats (`SKAM_TIMELINE`): deltas between two probes of
    // the same site are one trip's cycles. A role with no probe is silent.
    let role_name = |src: u32| match src {
        6 => "reader",
        7 => "unpack",
        8 => "math",
        9 => "pack",
        10 => "writer",
        _ => "",
    };
    for src in 6..=10u32 {
        let mut trips: Vec<u64> = Vec::new();
        let mut last: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
        for &(tok, cyc) in &events {
            let (s, ev) = mailbox::trace::split(tok);
            if s != src || ev != crate::passes::encode::TIMELINE_EVENT {
                continue;
            }
            if let Some(prev) = last.insert(mailbox::trace::detail(tok), cyc) {
                trips.push(cyc.saturating_sub(prev));
            }
        }
        if trips.is_empty() {
            continue;
        }
        let (mut mn, mut mx, mut tot) = (u64::MAX, 0u64, 0u64);
        for &t in &trips {
            mn = mn.min(t);
            mx = mx.max(t);
            tot += t;
        }
        eprintln!("[trace]   trips {:<7} n={:<3} min={mn} mean={} max={mx} per trip", role_name(src), trips.len(), tot / trips.len() as u64);
    }
    if level >= 2 {
        for &(tok, cyc) in events.iter() {
            let (src, ev) = mailbox::trace::split(tok);
            eprintln!("[trace]   src{src} ev{ev} detail{} @{cyc}", mailbox::trace::detail(tok));
        }
    }
    // Role spans: START(1) -> PUSHED(2) -> RETIRED(3), per source 0..3.
    for src in 0..4u32 {
        let at = |ev: u32| events.iter().filter(|(t, _)| mailbox::trace::split(*t) == (src, ev)).map(|&(_, c)| c).collect::<Vec<_>>();
        let (starts, pushed, retired) = (at(1), at(2), at(3));
        if starts.is_empty() && src != 3 {
            continue;
        }
        let span = |a: &[u64], b: &[u64]| {
            let k = a.len().min(b.len());
            let (tot, mx) = (0..k).fold((0u64, 0u64), |(s, m), i| (s + b[i].saturating_sub(a[i]), m.max(b[i].saturating_sub(a[i]))));
            format!("n={k} tot={tot} max={mx} mean={}", if k > 0 { tot / k as u64 } else { 0 })
        };
        // The executor path emits START->RETIRED with no PUSHED between them;
        // the span is then START->RETIRED whole.
        if pushed.is_empty() {
            eprintln!("[trace] src{src} run {}", span(&starts, &retired));
        } else {
            eprintln!("[trace] src{src} push {} exec {}", span(&starts, &pushed), span(&pushed, &retired));
        }
    }
    // Mover entries: ENTRY_BEGIN(18) -> ENTRY_END(19), aggregated by detail.
    let mut by_kind: std::collections::BTreeMap<u32, (u64, u64, u64)> = std::collections::BTreeMap::new();
    let mut open: Option<(u32, u64)> = None;
    let mut lists: Vec<(u64, u64)> = Vec::new();
    let mut list_open: Option<u64> = None;
    let mut kicks: Vec<u64> = Vec::new();
    let mut roles_done: Vec<u64> = Vec::new();
    let mut throttle: u64 = 0;
    for &(tok, cyc) in &events {
        let (src, ev) = mailbox::trace::split(tok);
        if src != mailbox::trace::MOVER {
            continue;
        }
        match ev {
            16 => list_open = Some(cyc),
            17 => {
                if let Some(s) = list_open.take() {
                    lists.push((s, cyc));
                }
            }
            18 => open = Some((mailbox::trace::detail(tok), cyc)),
            19 => {
                if let Some((kind, s)) = open.take() {
                    let e = by_kind.entry(kind).or_default();
                    e.0 += 1;
                    e.1 += cyc.saturating_sub(s);
                    e.2 = e.2.max(cyc.saturating_sub(s));
                }
            }
            20 => kicks.push(cyc),
            21 => roles_done.push(cyc),
            22 => throttle = throttle.saturating_add(u64::from(mailbox::trace::detail(tok))),
            _ => {}
        }
    }
    for (kind, (count, tot, mx)) in &by_kind {
        eprintln!("[trace] mover entry kind {kind}: n={count} tot={tot} mean={} max={mx}", tot / count.max(&1));
    }
    let kick_span: Vec<u64> = kicks.iter().zip(&roles_done).map(|(a, b)| b.saturating_sub(*a)).collect();
    if !kick_span.is_empty() {
        let tot: u64 = kick_span.iter().sum();
        eprintln!("[trace] mover KICK->ROLES_DONE: n={} tot={tot} mean={}", kick_span.len(), tot / kick_span.len() as u64);
    }
    if lists.len() > 1 {
        let gaps: Vec<u64> = lists.windows(2).map(|w| w[1].0.saturating_sub(w[0].1)).collect();
        let tot: u64 = gaps.iter().sum();
        eprintln!("[trace] mover list gaps: n={} tot={tot} mean={} max={}", gaps.len(), tot / gaps.len() as u64, gaps.iter().max().copied().unwrap_or(0));
    }
    if throttle > 0 {
        eprintln!("[trace] mover THROTTLE total wait cycles {throttle}");
    }
    Ok(())
}

/// The phases of one launch, as wall time, printed when
/// [`launch_timing_enabled`] is set.
///
/// The install loop runs the same handful of steps once per tile, so its
/// readings are accumulated by name and printed as a total and a per-tile
/// share; a cached launch runs one step each and prints the same way with one
/// tile. `started` is `None` when timing is off, which makes every `lap`/`add`
/// a no-op and keeps a timed launch from allocating.
struct LaunchTiming {
    last: Option<std::time::Instant>,
    phases: Vec<(&'static str, std::time::Duration)>,
    tiles: u32,
}

impl LaunchTiming {
    fn new(tiles: u32) -> Self {
        let on = launch_timing_enabled();
        Self { last: on.then(std::time::Instant::now), phases: Vec::new(), tiles: tiles.max(1) }
    }

    /// Take a clock reading to hand to [`LaunchTiming::add`] later.
    fn started(&self) -> Option<std::time::Instant> {
        self.last.map(|_| std::time::Instant::now())
    }

    /// Charge everything since `since` to `name`.
    fn add(&mut self, name: &'static str, since: Option<std::time::Instant>) {
        let (Some(since), Some(_)) = (since, self.last) else {
            return;
        };
        let elapsed = since.elapsed();
        if let Some((_, total)) = self.phases.iter_mut().find(|(phase, _)| *phase == name) {
            *total += elapsed;
        } else {
            self.phases.push((name, elapsed));
        }
        self.last = Some(since + elapsed);
    }

    /// Charge the time since the last `lap` (or construction) to `name`.
    fn lap(&mut self, name: &'static str) {
        let Some(last) = self.last else {
            return;
        };
        let now = std::time::Instant::now();
        self.add(name, Some(last));
        self.last = Some(now);
    }

    /// Print one line with every phase, its total and its per-tile share.
    fn finish(mut self, label: &str) {
        let Some(last) = self.last else {
            return;
        };
        self.add("(unaccounted)", Some(last));
        let total: std::time::Duration = self.phases.iter().map(|(_, phase)| *phase).sum();
        let mut line = format!("launch timing {label}: {} tiles, {:.3} us total", self.tiles, total.as_secs_f64() * 1.0e6);
        for (name, phase) in &self.phases {
            let us = phase.as_secs_f64() * 1.0e6;
            line.push_str(&format!(", {name} {us:.3} us ({:.3} us/tile)", us / f64::from(self.tiles)));
        }
        eprintln!("{line}");
    }
}

/// Where a Quasar mover's boot stub lives: the image its reset vector jumps to.
///
/// All eight movers fetch L1 word 0 and every one of them is released the same
/// way, so word 0 holds a jump to one stub and the stub picks the image by
/// `mhartid`. The images are one [`QUASAR_IMAGE_STRIDE`] apart from
/// [`QUASAR_IMAGE_BASE`].
///
/// The stub sits exactly at `MEM_DM_FIRMWARE_BASE`
/// (`tt_isa::arch::quasar::l1::DM_FIRMWARE`), which is where a released mover
/// fetches and is already reserved for mover code. The images are placed at the
/// top of the 4 MiB L1, above every region the launch uses: the CBs are
/// laid out in the data arena ([`crate::passes::alloc::plan_cbs`], `0x2_0000` up to
/// Blackhole's `mailbox::MAILBOX_BASE`) and the program cache and argument
/// blocks follow it, all below `0x1_8000_0`. One [`QUASAR_IMAGE_STRIDE`] per
/// mover leaves room for the largest program the launch accepts.
const QUASAR_STUB: u32 = 0xF000;
/// The word the unpack hart sets once it has seeded the semaphores, and the
/// math and pack harts spin on before their first one.
///
/// A semaphore nobody has seeded has a maximum of zero, so the two consumers
/// cannot wait on one; the launch stages this word cleared, and the flag is what
/// makes the seed visible before either consumer takes a semaphore. It sits
/// above every region a launch stages (the CBs, the program cache, the
/// argument blocks, all below `0x1_8000_0`) and below the movers' images.
pub const QUASAR_READY_AT: u32 = 0x10_0000;
/// One generation-stamped completion word per role: a hart stores the launch's
/// generation before it parks, and the host waits for every role the module
/// starts before it resets the harts. A launch's images are independent, so
/// the mover that reports is not always the last one to finish; resetting the
/// others mid-program leaves the Tensix engines in a state that wedges the next
/// launch.
pub const QUASAR_DONE_AT: u32 = QUASAR_READY_AT + 0x20;
const QUASAR_DONE_READER: u32 = QUASAR_DONE_AT;
const QUASAR_DONE_UNPACK: u32 = QUASAR_DONE_AT + 4;
const QUASAR_DONE_MATH: u32 = QUASAR_DONE_AT + 8;
const QUASAR_DONE_PACK: u32 = QUASAR_DONE_AT + 12;
const QUASAR_DONE_WRITER: u32 = QUASAR_DONE_AT + 16;
const QUASAR_DONE_WORDS: usize = 5;
const QUASAR_IMAGE_BASE: u32 = 0x3C_0000;
const QUASAR_IMAGE_STRIDE: u32 = 0x2000;
/// The two movers a launch runs: a tile's movers are 0..=7, and tt-metal keeps
/// 0 and 1 for its own ISR and remapper, so a kernel's movers start at 2.
const QUASAR_READER_HART: u8 = 2;
const QUASAR_WRITER_HART: u8 = 3;
/// The three compute harts of engine 0, in tt-metal's thread order: 0 unpacks,
/// 1 does the math, 2 packs, 3 isolates the SFPU (`ckernel_trisc_id.h:10-14`).
const QUASAR_UNPACK_TRISC: u8 = 0;
const QUASAR_MATH_TRISC: u8 = 1;
const QUASAR_PACK_TRISC: u8 = 2;
/// Where a compute hart's image is staged.
///
/// tt-metal puts a TRISC's firmware at `MEM_TRISC0_FIRMWARE_BASE` with a 5 KiB
/// stride (`dev_mem_map.h:114-117`), but that is the *firmware* slot and an
/// unfolded kernel's program does not fit in it: a launch stages its own image,
/// so it takes its own slots, above the CBs and argument blocks (all below
/// `0x1_8000_0`) and below the movers' images at `0x3C_0000`.
const QUASAR_COMPUTE_BASE: u32 = 0x20_0000;
/// 32 KiB per hart: an unfolded lane kernel's program is a few thousand words
/// (gelu's math image is 23 KiB), far past tt-metal's 5 KiB firmware slot.
const QUASAR_TRISC_IMAGE_STRIDE: u32 = 0x8000;

/// The image of the mover with hart id `hart`.
fn quasar_image(hart: u8) -> u32 {
    QUASAR_IMAGE_BASE + QUASAR_IMAGE_STRIDE * u32::from(hart)
}

/// The stub every mover runs first: read the hart id, jump to that hart's image,
/// and hand it the launch's argument block in `a0`.
///
/// A Quasar mover has no launch message of its own: it fetches at L1 word 0,
/// and `quasar_start_at` points that word here. `mhartid` (CSR 0xF14) is the
/// only thing that tells the eight movers apart, and the simulator was measured
/// to return 0..=7 there.
/// Where the movers' stacks sit: one 4 KiB slot per hart above the images
/// (`QUASAR_IMAGE_BASE + 8 * QUASAR_IMAGE_STRIDE = 0x3E_0000`).
///
/// A mover hart starts with `sp` zero on the Quasar simulator (measured
/// 2026-12-15: the reader's first spill store lands at addr −4), and no
/// firmware runs to seed it as Blackhole's does, so the stub points `sp` at
/// the top of the hart's slot before jumping to the image. The TRISC slots
/// follow the movers', one per trisc of engine 0.
const QUASAR_STACK_BASE: u32 = 0x3E_0000;
const QUASAR_TRISC_STACK_BASE: u32 = QUASAR_STACK_BASE + 8 * 0x1000;

fn quasar_stub(args: u32) -> Vec<u32> {
    use crate::riscv::reg;
    let base = QUASAR_IMAGE_BASE >> 12;
    let mut words = Vec::with_capacity(11);
    words.push(crate::riscv::csrr(reg::T0, crate::riscv::MHARTID));
    // Keep the hart id in t2 for the stack slot, then scale t0 to the image.
    words.push(crate::riscv::addi(reg::T2, reg::T0, 0));
    words.push(crate::riscv::slli(reg::T0, reg::T0, QUASAR_IMAGE_STRIDE.trailing_zeros()));
    words.push(crate::riscv::lui(reg::T1, base));
    words.push(crate::riscv::add(reg::T0, reg::T0, reg::T1));
    // `sp = QUASAR_STACK_BASE + hart * 0x1000 + 0xf00` (top of the slot).
    words.push(crate::riscv::slli(reg::T2, reg::T2, 12));
    words.push(crate::riscv::lui(reg::T1, QUASAR_STACK_BASE >> 12));
    words.push(crate::riscv::add(reg::SP, reg::T1, reg::T2));
    words.push(crate::riscv::addi(reg::SP, reg::SP, 0xF00));
    // `li a0, args`: the argument block, as the launch's `a0` on every other
    // chip would carry it.
    let high = args.wrapping_add(0x800) >> 12;
    let low = args as i32 - ((high as i32) << 12);
    words.push(crate::riscv::lui(reg::A0, high));
    words.push(crate::riscv::addi(reg::A0, reg::A0, low));
    words.push(crate::riscv::jalr(reg::ZERO, reg::T0, 0));
    words
}

/// Turn a mover program into a self-contained image.
///
/// The rendered program ends in `ret`, because on Blackhole a resident
/// executor calls it. A Quasar mover is not called by anything: the host starts
/// it at its first word, so `ret` would jump to whatever `ra` happens to hold.
/// The last word is therefore replaced by the launch's epilogue — publish the
/// generation, or park — and the hart never returns.
fn quasar_finish(mut words: Vec<u32>, ack: bool, done_at: u32) -> Vec<u32> {
    use crate::riscv::reg;
    if words.last() == Some(&crate::riscv::ret()) {
        words.pop();
    }
    words.extend(quasar_done_store(done_at));
    if ack {
        words.extend(quasar_ack());
    } else {
        words.push(crate::riscv::jal(reg::ZERO, 0));
    }
    words
}

/// A 32-bit `lui`+`addi` pair.
fn quasar_li(rd: u8, imm: u32) -> [u32; 2] {
    let high = imm.wrapping_add(0x800) >> 12;
    let low = imm as i32 - ((high as i32) << 12);
    [crate::riscv::lui(rd, high), crate::riscv::addi(rd, rd, low)]
}

/// Publish the launch generation to this role's done word before parking.
fn quasar_done_store(done_at: u32) -> Vec<u32> {
    use crate::riscv::reg;
    let mut words = Vec::with_capacity(6);
    words.extend(quasar_li(reg::T0, done_at));
    words.extend(quasar_li(reg::T2, quasar_mailbox::GENERATION as u32));
    words.push(crate::riscv::lw(reg::T1, reg::T2, 0));
    words.push(crate::riscv::sw(reg::T1, reg::T0, 0));
    words
}

/// The words that publish the launch generation once a mover's program is done.
///
/// A Quasar launch has no resident runner to do it: the program is an image the
/// host starts, so the epilogue is appended to the image of the mover that
/// finishes last. `a0` and the caller-saved registers are free by then.
fn quasar_ack() -> Vec<u32> {
    use crate::riscv::reg;
    vec![
        crate::riscv::lw(reg::T1, reg::ZERO, quasar_mailbox::GENERATION as i32),
        crate::riscv::sw(reg::T1, reg::ZERO, quasar_mailbox::ACK as i32),
        crate::riscv::jal(reg::ZERO, 0),
    ]
}

/// Run a module on a Quasar: stage the two movers' images and the CB interface,
/// start them, and wait for the one that reports.
///
/// This is the whole launch. There is no dispatch firmware on this chip, no
/// fan-out tree and no resident executor: the host writes the images and the
/// arguments, points the reset vector at the stub, releases the two movers and
/// waits for the generation. A module with datapath work has no Quasar program
/// (its unpacker and packer configuration is still Blackhole's) and is refused
/// rather than run with a program that configures the wrong registers.
fn quasar_launch(device: &mut Device, module: &Module, params: &[u64], grid: [u32; 2]) -> Result<(), ttStatus> {
    let program = module.quasar();
    if program.reader.is_empty() && program.writer.is_empty() {
        refuse!(ttStatus::TT_ERROR_EMPTY_MODULE, "this Quasar program has no reader and no writer, so a launch has no movers to run");
    }
    // The logical grid the module asks for, as physical tiles, row-major. Each
    // tile runs the whole program against its own argument block: no dispatch
    // firmware exists to fan the launch out, so the host stages and starts every
    // tile itself.
    let mut tiles = Vec::with_capacity(grid[0] as usize * grid[1] as usize);
    for y in 0..grid[1] {
        for x in 0..grid[0] {
            tiles.push(((x, y), device.tile_at(x, y)?));
        }
    }
    // The logical-to-physical coordinate map, one packed endpoint per
    // `(x, y)`, exactly as `program_cache` puts it in the DRAM record for
    // Blackhole's dispatcher. On Quasar there is no dispatcher to load it, so
    // the host stages it beside the arguments. A multicast expand reads
    // `module.coords` to turn its logical rectangle into physical endpoints.
    let mut coords_words = vec![0u32; crate::kernel::COORDS_WORDS];
    for y in 0..device.rows() as u32 {
        for x in 0..device.columns() as u32 {
            let at = (y * crate::kernel::COORD_COLUMNS + x) as usize;
            coords_words[at] = device.tile_at(x, y).map(|tile| u32::from(tile.packed())).unwrap_or(0);
        }
    }
    // Stage and start every tile before waiting for any of them: a tile's harts
    // are its own, and the grid is meant to run at once.
    let mut started: Vec<(NocCoord, u32)> = Vec::with_capacity(tiles.len());
    for ((x, y), tile) in &tiles {
        device.select(*tile);
        // This core's logical coordinate: `%x = grid.x` and `%y = grid.y` read
        // it, the same host-written `core_info` Blackhole's dispatch stages.
        device.forget_staged(u64::from(crate::kernel::QUASAR_CORE_INFO), 8);
        device.stage_words(u64::from(crate::kernel::QUASAR_CORE_INFO), &[*x, *y])?;
        let args = args_for(device, module, params, grid, *tile, None)?[0].1.clone();
        device.stage_words(u64::from(module.program_area), &args)?;
        // The multicast sites' protocol words, the same table the Blackhole
        // launch stages, and the coordinate map the expand prologue reads to
        // turn its logical rectangle into physical endpoints. Quasar has no
        // dispatcher firmware to stage the module's tables, so the host writes
        // them beside the arguments; a module with no `expand` site reads
        // neither table.
        if module.mcast_sites != 0 {
            device.forget_staged(u64::from(module.coords), 4 * coords_words.len() as u64);
            device.stage_words(u64::from(module.coords), &coords_words)?;
            let site_words = (crate::kernel::McastSite::BYTES / 4) as usize;
            let mut words = Vec::with_capacity(module.mcast_sites as usize * site_words);
            for _ in 0..module.mcast_sites {
                let mut site = vec![0u32; site_words];
                site[(crate::kernel::McastSite { base: 0 }.one() / 4) as usize] = 1;
                words.extend_from_slice(&site);
            }
            device.forget_staged(u64::from(module.mcast_base), 4 * words.len() as u64);
            device.stage_words(u64::from(module.mcast_base), &words)?;
        }
        // The last launch's harts advanced this table's counters and set the
        // ready flag, so the cached words for those ranges are not what is in L1
        // any more.
        device.forget_staged(u64::from(module.iface), 4 * module.iface_words.len() as u64);
        device.forget_staged(u64::from(QUASAR_READY_AT), 4);
        if !module.iface_words.is_empty() {
            device.stage_words(u64::from(module.iface), &module.iface_words)?;
        }
        device.stage_words(u64::from(QUASAR_STUB), &quasar_stub(module.program_area))?;
        device.stage_words(u64::from(QUASAR_READY_AT), &[0])?;
        device.forget_staged(u64::from(QUASAR_DONE_AT), 4 * QUASAR_DONE_WORDS as u64);
        device.stage_words(u64::from(QUASAR_DONE_AT), &[0; QUASAR_DONE_WORDS])?;
        // The mover that reports the result: the writer drains what the reader
        // pushed; with no writer the reader is the whole launch. The host still
        // waits on every role's done word before it resets the harts.
        let mut harts: Vec<(u8, u32)> = Vec::new();
        if !program.reader.is_empty() {
            harts.push((QUASAR_READER_HART, quasar_image(QUASAR_READER_HART)));
        }
        if !program.writer.is_empty() {
            harts.push((QUASAR_WRITER_HART, quasar_image(QUASAR_WRITER_HART)));
        }
        for (hart, at) in &harts {
            let (words, done_at) = match *hart {
                h if h == QUASAR_READER_HART => (&program.reader, QUASAR_DONE_READER),
                _ => (&program.writer, QUASAR_DONE_WRITER),
            };
            let ack = harts.last().map(|(h, _)| *h) == Some(*hart);
            let image = quasar_finish(words.clone(), ack, done_at);
            if 4 * image.len() as u32 > QUASAR_IMAGE_STRIDE {
                refuse!(
                    ttStatus::TT_ERROR_PROGRAM_AREA_SIZE,
                    "a mover's image is {} words; a Quasar image slot holds {} words",
                    image.len(),
                    QUASAR_IMAGE_STRIDE / 4
                );
            }
            device.stage_words(u64::from(*at), &image)?;
        }
        // The three compute harts, each in its own firmware slot, held in reset
        // until its image is staged (`MEM_TRISC0_FIRMWARE_BASE` and the 5 KiB
        // stride, `dev_mem_map.h:114-117`).
        let mut triscs: Vec<(Core, u32)> = Vec::new();
        for (trisc, words, done_at) in [
            (QUASAR_UNPACK_TRISC, &program.unpack, QUASAR_DONE_UNPACK),
            (QUASAR_MATH_TRISC, &program.math, QUASAR_DONE_MATH),
            (QUASAR_PACK_TRISC, &program.pack, QUASAR_DONE_PACK),
        ] {
            if words.is_empty() {
                continue;
            }
            let core = Core::Math { engine: 0, trisc };
            let at = QUASAR_COMPUTE_BASE + QUASAR_TRISC_IMAGE_STRIDE * u32::from(trisc);
            let image = quasar_compute_image(words, module.program_area, QUASAR_TRISC_STACK_BASE + 0x1000 * u32::from(trisc) + 0xF00, done_at);
            if 4 * image.len() as u32 > QUASAR_TRISC_IMAGE_STRIDE {
                refuse!(
                    ttStatus::TT_ERROR_PROGRAM_AREA_SIZE,
                    "TRISC{trisc}'s image is {} words; a Quasar TRISC image slot holds {} words",
                    image.len(),
                    QUASAR_TRISC_IMAGE_STRIDE / 4
                );
            }
            device.stage_words(u64::from(at), &image)?;
            triscs.push((core, at));
        }
        for (core, at) in &triscs {
            // A TRISC holds reset with the bit set and starts when it is
            // cleared, so it is held before its reset PC is pointed at the
            // image.
            device.quasar_set_reset(*core, true)?;
            device.quasar_start_at(*core, u64::from(*at))?;
        }
        // The reset vector: word 0 of L1, which every released mover fetches.
        device.quasar_start_at(Core::Dm(QUASAR_READER_HART), u64::from(QUASAR_STUB))?;
        // Everything staged is visible before a hart is released.
        device.l1_barrier()?;
        let generation = device.quasar_start()?;
        for (core, _) in &triscs {
            device.quasar_set_reset(*core, false)?;
        }
        for (hart, _) in &harts {
            device.quasar_set_reset(Core::Dm(*hart), false)?;
        }
        started.push((*tile, generation));
    }
    let mut result = Ok(());
    let mut done_words = Vec::new();
    if !program.reader.is_empty() {
        done_words.push(QUASAR_DONE_READER);
    }
    if !program.unpack.is_empty() {
        done_words.push(QUASAR_DONE_UNPACK);
    }
    if !program.math.is_empty() {
        done_words.push(QUASAR_DONE_MATH);
    }
    if !program.pack.is_empty() {
        done_words.push(QUASAR_DONE_PACK);
    }
    if !program.writer.is_empty() {
        done_words.push(QUASAR_DONE_WRITER);
    }
    for (tile, generation) in started {
        device.select(tile);
        let done = device.quasar_await(
            generation,
            &done_words,
            Some(crate::device::QuasarDump {
                iface: module.iface,
                count: module.cbs.len(),
                program_area: module.program_area,
                cb4_base: module.cbs.get(4).map(|cb| cb.base),
                mcast_base: (module.mcast_sites != 0).then_some(module.mcast_base),
                mcast_sites: module.mcast_sites,
            }),
        );
        for hart in 0..8u8 {
            let _ = device.quasar_set_reset(Core::Dm(hart), true);
        }
        for trisc in [QUASAR_UNPACK_TRISC, QUASAR_MATH_TRISC, QUASAR_PACK_TRISC] {
            let _ = device.quasar_set_reset(Core::Math { engine: 0, trisc }, true);
        }
        if done.is_err() && result.is_ok() {
            result = done;
        }
    }
    result
}

/// Turn a compute program into an image a Quasar TRISC can be started at.
///
/// `a0` is the launch's argument block, which the movers' stub supplies and a
/// TRISC has no supplier for, so the image starts with `li a0, args`. Its
/// trailing `ret` becomes a park for the same reason it does for a mover: no
/// executor calls this hart.
fn quasar_compute_image(words: &[u32], args: u32, stack: u32, done_at: u32) -> Vec<u32> {
    use crate::riscv::reg;
    let high = args.wrapping_add(0x800) >> 12;
    let low = args as i32 - ((high as i32) << 12);
    let mut image = Vec::with_capacity(words.len() + 6);
    image.push(crate::riscv::lui(reg::A0, high));
    image.push(crate::riscv::addi(reg::A0, reg::A0, low));
    // A TRISC hart also starts with `sp` zero here (see `QUASAR_STACK_BASE`).
    let high = stack.wrapping_add(0x800) >> 12;
    let low = stack as i32 - ((high as i32) << 12);
    image.push(crate::riscv::lui(reg::SP, high));
    image.push(crate::riscv::addi(reg::SP, reg::SP, low));
    image.extend_from_slice(words);
    if image.last() == Some(&crate::riscv::ret()) {
        image.pop();
    }
    image.extend(quasar_done_store(done_at));
    image.push(crate::riscv::jal(reg::ZERO, 0));
    image
}

/// The header of a ring slot: the module tag and the generation, before the
/// argument arrays, so it names the module before the module's width is known.
fn ring_header_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring.base + slot * ring.stride
}

/// A ring slot's reader array, after its header.
fn ring_slot_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring_header_at(ring, slot) + crate::wire::RING_HEADER_BYTES
}

/// A ring slot's generation word: the record's last word, the one the consumer
/// polls for a filled slot. The record's width is the ring's (a different width
/// installs a new ring), so the offset is fixed.
fn ring_generation_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring_header_at(ring, slot) + crate::wire::ring_record_bytes_max() - 4
}

/// A ring slot's done word, the last word of the slot.
fn ring_done_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring_header_at(ring, slot) + crate::wire::ring_done_offset(ring.stride)
}

/// The barrier word of a GDDR channel: offset 0, as tt-metal's
/// `DRAM_BARRIER_BASE` (`bh_hal.cpp:34-37`, `DRAM_BARRIER_SIZE` = 64 bytes).
/// It lies below [`crate::device`]'s first allocation, so a launch never reads
/// a tensor there and no tensor is ever written there.
const DRAM_BARRIER: u64 = 0;

/// The two values tt-metal alternates through the barrier word (`MemBarFlag`,
/// `umd/device/types/cluster_types.hpp:106-109`): a barrier writes one and
/// reads it back, so every earlier write to the channel has been committed,
/// and a value the previous barrier left behind can never be mistaken for this
/// one because every barrier uses the other value first.
use crate::device::{BARRIER_POLLS, BARRIER_RESET, BARRIER_SET};

/// Slot 0 and 1: RISCV B's reader and writer. 3..6: T0/T1/T2.
const SLOT_READER: u32 = 0;
const SLOT_WRITER: u32 = 1;
const ROLE_SLOT: [u32; 3] = [3, 4, 5];
// The dispatcher's descriptor is the wire layout (`crate::wire`), shared with
// `firmware/src/dispatch.rs`. Every word the host does not stage here is
// written by the card from the DRAM record it reads on a slot-tag change
// (`load_module` and `slot_tag`).
use crate::wire::{
    DESC_DISPATCHER, DESC_FIELDS, DESC_MODULE_ID, DESC_PROGRAM_BASE, DESC_RECORD_HI, DESC_RECORD_LO, DESC_RESIDENT_HI, DESC_RESIDENT_LO, DESC_RING_BASE,
    DESC_RING_DEPTH, DESC_RING_RPTR, DESC_RING_STRIDE, DESC_RING_WRITER_OFFSET,
};
/// The live CB interface table's bytes ([`crate::riscv::cb`]).
const IFACE_TABLE_BYTES: u32 = crate::riscv::cb::COUNT * crate::riscv::cb::STRIDE;

/// The pristine CB interface table: the copy the allocator reserves immediately
/// after the live one (`src/alloc.rs`, `plan_cbs`), so a launch installs the
/// table from L1 instead of through B's dump block.
/// The CB interface table's pristine copy, immediately after the live one.
pub(crate) fn iface_pristine(module: &Module) -> u32 {
    module.iface + IFACE_TABLE_BYTES
}

/// A tile's NoC endpoint, packed into one word: the coordinate a NoC request
/// names, not the logical grid coordinate a module sees.
fn endpoint_of(tile: NocCoord) -> u32 {
    u32::from(tile.x()) | (u32::from(tile.y()) << 8)
}

/// The six programs' offsets from the staging base, in the order (reader,
/// writer, setup, T0, T1, T2), each at the next 16-byte boundary.
///
/// The address goes through the role's launch message, so a slot need not be
/// fixed or of a fixed size: each program gets the room it actually needs, and
/// the six together may use the whole cache below the arguments. tt-metal has
/// no per-role slot either — a kernel binary is bounded by the L1 program
/// region (`MEM_MAX_KERNEL_SIZE` is 1497 KiB on Blackhole, `dev_mem_map.h:79-80`)
/// and shares L1 with the CBs at run time — so a fixed 32 KiB slot would be a
/// limit of this driver, not of the hardware.
///
/// The DRAM record stores these same offsets (`crate::program_cache`): the
/// dispatcher adds the staging base the descriptor names, so the record does
/// not depend on where a launch stages the programs.
pub(crate) fn program_l1_offsets(module: &Module, cores: &[Vec<u32>; 3]) -> Result<[u32; 6], ttStatus> {
    let sizes = [
        module.reader().len(),
        module.writer().len(),
        module.setup().len(),
        cores[0].len(),
        cores[1].len(),
        cores[2].len(),
    ];
    let mut at = [0u32; 6];
    let mut next = 0u32;
    for (slot, words) in at.iter_mut().zip(sizes) {
        *slot = next;
        let bytes = u32::try_from(words).ok().and_then(|n| n.checked_mul(4)).ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
        next = next.checked_add(bytes).map(|end| end.div_ceil(16) * 16).ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
    }
    Ok(at)
}

/// The six programs' L1 slots at `base`, refusing a launch whose programs would
/// run into the fan-out lists.
pub(crate) fn program_slots_at(module: &Module, cores: &[Vec<u32>; 3], base: u32) -> Result<[u32; 6], ttStatus> {
    let offsets = program_l1_offsets(module, cores)?;
    let end = module.program_end;
    let mut slots = [0u32; 6];
    for (slot, offset) in slots.iter_mut().zip(offsets) {
        *slot = base.checked_add(offset).ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
        if *slot > end {
            fail!(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE, "a program slot at {slot:#x} passes the data arena at {end:#x}")
        }
    }
    Ok(slots)
}

/// Open the device. Idempotent; the simulator is initialized once per process.
///
/// The transport is chosen the way tt-metal chooses: if `$TT_METAL_SIMULATOR`
/// names a shared object, the simulator is used, and otherwise the card
/// (`Device::open_hardware`). `TT_HARDWARE=1` is additionally required before this
/// driver will touch silicon — a bring-up gate that goes away once a kernel has
/// run on the card — so with neither variable set, [`init`] refuses rather than
/// guessing which of the two the caller wanted.
pub fn init() -> Result<(), ttStatus> {
    let mut device = lock()?;
    if device.is_none() {
        let simulator = std::env::var_os(crate::device::LIB_PATH_ENV).filter(|p| !p.is_empty());
        *device = Some(match simulator {
            Some(_) => Device::open()?,
            None => Device::open_hardware()?,
        });
    }
    Ok(())
}

/// Close the device. DRAM allocations from this device are gone; a later
/// [`init`] opens a fresh one over the same simulator.
///
/// On the card, the chip is returned to its idle operating point first, as
/// tt-metal does when it closes a device (`LocalChip::close_device` ->
/// `set_power_state(LONG_IDLE)`, `local_chip.cpp:195-211`). This path only moves
/// the clock: it never resets the board — no `RESET_DEVICE` ioctl, no ARC reset
/// message, no backend pulse. tt-metal's `close_device` also calls
/// `assert_risc_reset(RiscType::ALL)`; that is a soft hold of the five cores, not
/// a board reset, and this driver already has its own holds (`Device::quiesce`
/// at open and `Kmd::hold_on_close` at descriptor close), so nothing here
/// repeats it.
pub fn release() -> Result<(), ttStatus> {
    // The close lowers the VRM the open raised; spacing the two transitions
    // keeps the supply from spiking (a burst has tripped the PSU). A simulator
    // has no power state, so it pays nothing.
    if std::env::var_os(crate::device::LIB_PATH_ENV).is_none() {
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    let mut device = lock()?;
    let result = match device.as_mut() {
        // A wedged device is not touched: the clock change would be a card
        // access the timeout latch exists to refuse, and the latch is cleared
        // only by the reopen `init` performs, never by `ttRelease`. Dropping the
        // `Device` below is what makes that reopen possible.
        Some(device) if device.is_wedged() => Ok(()),
        Some(device) => device.set_power_state(false),
        None => Ok(()),
    };
    *device = None;
    result
}

/// Reserve `bytes` of DRAM in `page`-sized pages, striped across the channels,
/// and return its handle.
pub fn alloc(bytes: usize, page: usize) -> Result<u64, ttStatus> {
    with_device(|d| d.alloc_interleaved(bytes, page))
}

/// Return the striped tensor `handle` names to the device's free lists.
pub fn free_tensor(handle: u64) -> Result<(), ttStatus> {
    with_device(|d| d.free_tensor(handle))
}

/// Copy host bytes into the tensor `address` names.
pub fn h2d(address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
    with_device(|d| d.dram_write(address, bytes))
}

/// Copy the tensor `address` names into host bytes.
pub fn d2h(address: u64, out: &mut [u8]) -> Result<(), ttStatus> {
    with_device(|d| d.dram_read(address, out))
}

/// Host bytes written into a tile's L1 since the device opened.
pub fn host_l1_bytes() -> Result<u64, ttStatus> {
    with_device(|d| Ok(d.host_l1_bytes()))
}

/// Host bytes written into DRAM since the device opened.
pub fn host_dram_bytes() -> Result<u64, ttStatus> {
    with_device(|d| Ok(d.host_dram_bytes()))
}

/// Run a module over its grid with one launch argument per parameter.
///
/// A tensor parameter's argument is its DRAM address; a scalar parameter's is
/// its value, as CUDA's kernel parameter buffer holds values for scalars and
/// addresses for pointers. A grid extent may be a launch-bound value too, so it
/// is resolved here, before any core starts. The launch arguments are built
/// here, not by the caller: the grid, this tile's coordinate, and each
/// parameter's word(s). A count that disagrees with the module is refused.
/// Every failure is a [`ttStatus`] variant; there is no second error channel
/// and no string error.
pub fn launch(module: &Module, params: &[u64]) -> Result<(), ttStatus> {
    if module.params.len() != params.len() {
        refuse!(ttStatus::TT_ERROR_ARGUMENT, "the launch passed {} parameters; the module declares {}", params.len(), module.params.len());
    }
    let grid = resolve_grid(module, params)?;
    if module.is_empty() {
        refuse!(ttStatus::TT_ERROR_UNSUPPORTED, "the module has no reader, no writer and no compute program, so there is nothing to launch");
    }
    with_device(|device| {
        let debug = debug_enabled();
        let trace = trace_enabled();
        let started = launch_timing_enabled().then(std::time::Instant::now);
        let pending = begin_inner(device, module, params, grid, debug, false)?;
        let submitted = started.map(|at| at.elapsed());
        pending.await_all_with(device, debug, trace)?;
        if let (Some(submitted), Some(started)) = (submitted, started) {
            eprintln!(
                "launch timing await: {:.3} us (submit {:.3} us, total {:.3} us)",
                started.elapsed().as_secs_f64() * 1.0e6 - submitted.as_secs_f64() * 1.0e6,
                submitted.as_secs_f64() * 1.0e6,
                started.elapsed().as_secs_f64() * 1.0e6
            );
        }
        Ok(())
    })
}

/// Where one started launch reports completion.
#[derive(Clone, Copy, Debug)]
enum Cell {
    /// The done word of the ring slot the dispatcher consumed, on the
    /// dispatcher tile.
    Done {
        tile: NocCoord,
        at: u32,
        generation: u32,
        /// The ring slot the launch filled, so completing it retires that slot
        /// on the host without a later launch reading its words.
        slot: u32,
        /// B's read pointer after it consumes this slot: the host refuses at
        /// once if B has already passed the slot while its done word still
        /// holds a different generation.
        slot_after: u32,
    },
}

/// The shared state of one pending launch, in one allocation.
#[derive(Debug)]
struct PendingState {
    /// The launch's one completion cell, or `None` for a host-side user event.
    cell: Option<Cell>,
    complete: AtomicBool,
}

/// A launch that has been started and not yet acknowledged: the generation each
/// started cell must report, and nothing else. [`Pending::await_all`] waits for
/// them; [`crate::queue`] hands the same value to an event, which is what makes
/// an OpenCL-shaped queue possible without moving the staging.
#[derive(Clone, Debug)]
pub struct Pending {
    /// Shared by every clone: a launch can be waited for twice — the queue's
    /// event and the check-6 write-conflict wait clone the same value — and a
    /// ring slot's done word can be overwritten by a later lap before the
    /// second waiter runs. The first successful wait records completion here,
    /// so the second is idempotent without reading a reused word.
    state: Arc<PendingState>,
}

impl Pending {
    fn new(cell: Option<Cell>) -> Self {
        let complete = cell.is_none();
        Self { state: Arc::new(PendingState { cell, complete: AtomicBool::new(complete) }) }
    }

    /// A pending with nothing behind it: a user event.
    #[must_use]
    pub fn empty() -> Self {
        Self::new(None)
    }

    /// A launch the dispatcher consumed from ring `slot`: its done word is where
    /// the host hears about it.
    fn slot(tile: NocCoord, at: u32, generation: u32, slot_after: u32, slot: u32) -> Self {
        Self::new(Some(Cell::Done { tile, at, generation, slot, slot_after }))
    }

    /// Whether completion has already been recorded, with no device access.
    pub(crate) fn is_complete_flag(&self) -> bool {
        self.state.complete.load(Ordering::Relaxed)
    }

    /// Whether every started cell has reported, without waiting.
    pub fn is_complete(&self, device: &mut Device) -> Result<bool, ttStatus> {
        if self.is_complete_flag() {
            return Ok(true);
        }
        if let Some(Cell::Done { tile, at, generation, .. }) = self.state.cell {
            device.select(tile);
            if device.read32_poll(u64::from(at))? != generation {
                return Ok(false);
            }
        }
        self.state.complete.store(true, Ordering::Relaxed);
        Ok(true)
    }

    /// Wait for every started cell, reporting the first panic or timeout.
    /// Idempotent: neither `ACK` nor a done word is cleared by its launch, and a
    /// completion already recorded here survives a ring slot's reuse.
    pub fn await_all(&self, device: &mut Device) -> Result<(), ttStatus> {
        let debug = debug_enabled();
        let trace = trace_enabled();
        self.await_all_with(device, debug, trace)
    }

    fn await_all_with(&self, device: &mut Device, debug: bool, trace: bool) -> Result<(), ttStatus> {
        if self.is_complete_flag() {
            return Ok(());
        }
        if let Some(Cell::Done { tile, at, generation, slot, slot_after }) = self.state.cell {
            device.select(tile);
            let mb = mailbox::launch::Mailbox::b();
            if debug {
                eprintln!("[launch] await: tile ({}, {}) done word {at:#x} == generation {generation}", tile.x(), tile.y(),);
                debug_niu(device, "before");
            }
            device.await_done(mb, at, generation, Some(slot_after))?;
            if trace {
                dump_trace(device, tile)?;
            }
            device.note_slot_acked(slot, generation);
            if debug {
                debug_niu(device, "after");
                eprintln!("[launch] await: cell complete");
            }
        }
        self.state.complete.store(true, Ordering::Relaxed);
        Ok(())
    }
}

/// Print the mover NIU's completion counters under `SKAM_DEBUG`, before and
/// after a launch. `WR_ACK_RECEIVED` is the writer's barrier source; the per-ID
/// levels say whether the issue was counted. A successful launch prints a
/// before/after pair, which is the measurement of what the ack counter does for
/// this write class; a stuck one is dumped by the timeout instead.
fn debug_niu(device: &mut Device, when: &str) {
    use tt_isa::arch::blackhole::noc::niu;
    let reqs = niu::reqs_outstanding(crate::passes::mover::TXN);
    let outgoing = 0x0200 + (32 + crate::passes::mover::TXN.index() as u64) * 4;
    for (name, base) in [("Noc0", niu::NOC0_BASE), ("Noc1", niu::NOC1_BASE)] {
        let acked = device.read32(base + niu::WR_ACK_RECEIVED).unwrap_or(0xdead_beef);
        let rd = device.read32(base + niu::RD_RESP_RECEIVED).unwrap_or(0xdead_beef);
        let out = device.read32(base + reqs).unwrap_or(0xdead_beef);
        let going = device.read32(base + outgoing).unwrap_or(0xdead_beef);
        eprintln!(
            "[launch] niu {when}: {name} wr_ack {acked} rd_resp {rd} reqs_outstanding({}) {} outgoing {}",
            crate::passes::mover::TXN.index(),
            out & 0xFF,
            going & 0xFF,
        );
    }
}

/// Start `module` without waiting for it: the staging and the generation are
/// [`launch`]'s, and the returned [`Pending`] is its second half. This is the
/// queue's enqueue.
pub fn launch_begin(module: &Module, params: &[u64]) -> Result<Pending, ttStatus> {
    let grid = resolve_grid(module, params)?;
    with_device(|device| {
        let debug = debug_enabled();
        begin_inner(device, module, params, grid, debug, true)
    })
}

/// Wait for a started launch from outside the device lock.
///
/// The host's own share of a launch is only what this wait measures; the
/// kernel's span is the firmware's `SKAM_TRACE` timestamps. Printing both
/// separates "the launch is slow" from "the kernel is slow".
pub fn await_pending(pending: &Pending) -> Result<(), ttStatus> {
    let started = launch_timing_enabled().then(std::time::Instant::now);
    // The tile's free-running wall clock (`DebugTimestamper.md`: one tick per
    // tile cycle). Taken across the wait it says how many cycles the launch
    // actually occupied, which is the only way to read a kernel's span against
    // the host's microseconds: the timestamper's tick rate is the tile clock,
    // not a documented constant.
    let clock = |device: &mut Device| -> u64 {
        let lo = device.read32(TS_WALL_L).unwrap_or(0) as u64;
        let hi = device.read32(TS_WALL_L + 4).unwrap_or(0) as u64;
        (hi << 32) | lo
    };
    let before = started.map(|_| with_device(|device| Ok(clock(device)))).transpose()?;
    let result = with_device(|device| pending.await_all(device));
    if let (Some(started), Some(before)) = (started, before) {
        let us = started.elapsed().as_secs_f64() * 1e6;
        let ticks = with_device(|device| Ok(clock(device))).unwrap_or(0).wrapping_sub(before);
        eprintln!("launch timing wait: {us:.3} us, {ticks} tile ticks => {:.0} MHz", ticks as f64 / us / 1000.0);
    }
    result
}

/// Whether a started launch has been acknowledged, from outside the device
/// lock.
pub fn pending_complete(pending: &Pending) -> Result<bool, ttStatus> {
    with_device(|device| pending.is_complete(device))
}

/// Start `module` without waiting for it: the staging and the generation are
/// [`launch`]'s, and the returned [`Pending`] is its second half.
pub fn begin(device: &mut Device, module: &Module, params: &[u64], grid: [u32; 2]) -> Result<Pending, ttStatus> {
    let debug = debug_enabled();
    begin_inner(device, module, params, grid, debug, true)
}

/// The launch's start half. `debug` is the launch's one `SKAM_DEBUG` read;
/// `track_writes` records the launch's written buffers for a later launch's
/// conflict check. The synchronous path holds the device lock through its await
/// and completes before it releases, so it never needs that record.
fn begin_inner(device: &mut Device, module: &Module, params: &[u64], grid: [u32; 2], debug: bool, track_writes: bool) -> Result<Pending, ttStatus> {
    // Each tensor argument must hold the parameter it declares, checked before
    // any device state changes: a short one makes the body walk past the
    // caller's allocation (the wedge class).
    if let Some(reason) = capacity_refusal(device, module, params) {
        eprintln!("libskamandros: {}: {reason}", ttStatus::TT_ERROR_ARGUMENT);
        return Err(ttStatus::TT_ERROR_ARGUMENT);
    }
    // A device a timeout left stranded refuses before any card access; the
    // latch's only clear is a reopen (`runtime::init`).
    device.refuse_if_wedged()?;
    // The two chips launch differently and neither path can stand in for the
    // other: Blackhole runs its own firmware on five cores, Quasar has no such
    // firmware and runs the two movers the module carries for it. A Quasar
    // launch is synchronous, so it is complete before `begin` returns.
    if device.arch() == crate::device::Architecture::Quasar {
        if let Err(status) = quasar_launch(device, module, params, grid) {
            device.quasar_quiesce()?;
            return Err(status);
        }
        return Ok(Pending::empty());
    }
    // The addresses this launch writes, from the compiler's body-derived set.
    // A launch that would write one an unfinished launch wrote waits for that
    // launch first: two launches racing one answer buffer are invisible to a
    // per-launch check (`wait_for_written_buffers`). When this launch will not
    // record its write set and no launch is outstanding, there is nothing to
    // compare or remember.
    let mark = launch_timing_enabled().then(std::time::Instant::now);
    let outstanding = device.has_outstanding_writes();
    let written = if module.written.is_empty() || (!track_writes && !outstanding) {
        Vec::new()
    } else {
        written_addresses(module, params)
    };
    let listed = mark.map(|at| at.elapsed());
    if !written.is_empty() || outstanding {
        device.wait_for_written_buffers(&written, module.hash)?;
    }
    if let (Some(started), Some(listed)) = (mark, listed) {
        eprintln!(
            "launch timing write check: written addresses {:.3} us, conflict scan {:.3} us",
            listed.as_secs_f64() * 1.0e6,
            (started.elapsed() - listed).as_secs_f64() * 1.0e6
        );
    }
    let before = debug.then(|| device.host_l1_bytes());
    match run_begin(device, module, params, grid, debug) {
        Ok(pending) => {
            if let Some(before) = before {
                let after = device.host_l1_bytes();
                eprintln!(
                    "launch: host L1 bytes {} -> {} (this launch staged {}), host DRAM bytes {}",
                    before,
                    after,
                    after - before,
                    device.host_dram_bytes(),
                );
            }
            if track_writes {
                device.note_written_buffers(written, pending.clone(), module.hash);
            }
            Ok(pending)
        }
        Err(status) => Err(status),
    }
}

/// Upload `module`'s programs to its DRAM record, once, at `ttCompile`.
///
/// The launch model names a kernel address; it does not carry a program and it
/// does not write DRAM. The record and its address therefore exist before the
/// first launch, and the launch path's `program_record` only looks it up.
pub fn upload_module(module: &Module) -> Result<(), ttStatus> {
    // Quasar has no dispatcher or DRAM program record: `quasar_launch` stages
    // the images host-side per launch, so there is nothing to upload here.
    if matches!(module.programs, crate::module::ModulePrograms::Quasar(_)) {
        return Ok(());
    }
    with_device(|device| {
        let cores = if device.is_simulated() {
            &module.blackhole().cores
        } else {
            &module.blackhole().silicon_cores
        };
        device.program_record(module, cores).map(|_| ())
    })
}

/// Refuse a launch argument that cannot hold the parameter it binds, naming
/// the parameter and both sizes.
///
/// The two facts live apart: the program declares an element count
/// ([`crate::compile::param_bytes`], rounded to the tile pages the host
/// allocates in), and the caller passes a striped-tensor handle whose byte
/// count the device books ([`crate::device::Device::interleaved_at`]). A
/// launch argument is one word — an address — so nothing else compares them.
/// A buffer shorter than the declaration is the wedge class: the body walks
/// pages past the end of the caller's allocation, the NoC write is never
/// acknowledged, and the launch times out with no wrong value to point at.
///
/// The launch path runs the same scan inside `begin` before it touches any
/// state, so the refusal carries its reason on every launch entry; a handle
/// that is not a live allocation is left to `args_for`'s own refusal, which
/// names that one cause.
pub fn check_param_capacity(module: &Module, params: &[u64]) -> Result<(), String> {
    // No open device means no launch: the launch path reports that by itself.
    let Ok(refusal) = with_device(|device| Ok(capacity_refusal(device, module, params))) else {
        return Ok(());
    };
    let Some(reason) = refusal else {
        return Ok(());
    };
    eprintln!("libskamandros: {}: {reason}", ttStatus::TT_ERROR_ARGUMENT);
    Err(reason)
}

/// The refusal behind [`check_param_capacity`]: the first argument that cannot
/// hold its declared parameter, as the refusal's message.
fn capacity_refusal(device: &Device, module: &Module, params: &[u64]) -> Option<String> {
    for (index, kind) in module.params.iter().enumerate() {
        let (crate::compile::ParamKind::Tensor { .. } | crate::compile::ParamKind::TensorMut { .. }) = *kind else {
            continue;
        };
        let Some(&declared) = module.param_bytes.get(index) else {
            return Some(format!(
                "parameter {index} is a tensor, but the module carries no declared size for it ({} sizes for {} parameters)",
                module.param_bytes.len(),
                module.params.len()
            ));
        };
        let Some(&word) = params.get(index) else {
            continue;
        };
        let Some(live) = device.interleaved_at(word) else {
            continue;
        };
        if let Some(message) = capacity_error(index, declared, live.bytes as u64, live.page) {
            return Some(message);
        }
    }
    None
}

/// The refusal for a parameter whose allocation cannot hold its declaration,
/// or `None` when it can. Split from [`check_param_capacity`] so the decision
/// is testable without a device: the launch path's only input it needs is the
/// allocation's byte count and page.
///
/// The allocation is padded to its tile layout before the comparison: a
/// logical shape occupies whole pages (`ttMemAlloc` books them), so a caller
/// that asks for 136 bytes of a 4096-byte page still holds the page the
/// program declares. The declaration is compared in the same unit the program
/// declares it — bytes of whole pages — so a program that names 17 pages needs
/// 17 pages, however small the logical shape of its caller's tensor.
fn capacity_error(index: usize, declared: u64, allocated: u64, page: u32) -> Option<String> {
    if allocated >= declared {
        return None;
    }
    let page = u64::from(page).max(1);
    let padded = allocated.div_ceil(page) * page;
    (padded < declared).then(|| {
        format!(
            "parameter {index} declares {declared} bytes ({} of its {page} byte pages), but the launch's striped allocation holds {allocated} bytes ({} whole pages); the body would read or write past the caller's buffer",
            declared.div_ceil(page),
            padded / page
        )
    })
}

/// The DRAM addresses of the parameters the compiler says this launch writes,
/// in parameter order. Scalars are never in [`Module::written`]; the ordinals
/// come from [`crate::compile::written_params`] over the same parameter list.
fn written_addresses(module: &Module, params: &[u64]) -> Vec<u64> {
    let mut addresses = Vec::with_capacity(module.written.len());
    for &ordinal in &module.written {
        let index = ordinal as usize;
        match module.params.get(index) {
            Some(crate::compile::ParamKind::Tensor { .. }) | Some(crate::compile::ParamKind::TensorMut { .. }) => {
                addresses.push(*params.get(index).expect("a written parameter has a launch argument"));
            }
            Some(crate::compile::ParamKind::Scalar) => {
                unreachable!("written_params only returns tensor parameters")
            }
            None => unreachable!("written_params only returns declared parameters"),
        }
    }
    addresses
}

/// The grid extent of one axis, from the launch's scalar arguments. Zero, a
/// value beyond the part and a malformed expression are refused.
fn resolve_grid(module: &Module, params: &[u64]) -> Result<[u32; 2], ttStatus> {
    let mut grid = [0u32; 2];
    for (axis, term) in module.grid.iter().enumerate() {
        let value = grid_eval(term, module, params)?;
        grid[axis] = u32::try_from(value).ok().filter(|n| *n > 0).ok_or(ttStatus::TT_ERROR_GRID)?;
    }
    Ok(grid)
}

fn grid_eval(term: &crate::compile::GridTerm, module: &Module, params: &[u64]) -> Result<i64, ttStatus> {
    use crate::compile::GridTerm;
    use crate::dtype::BOp;
    let value = match term {
        GridTerm::Const(n) => i64::from(*n),
        GridTerm::Param(index) => {
            let index = *index as usize;
            if module.params.get(index) != Some(&crate::compile::ParamKind::Scalar) {
                refuse!(
                    ttStatus::TT_ERROR_GRID,
                    "a grid term names parameter {index}, which is {:?}; only a scalar parameter can be a grid extent",
                    module.params.get(index)
                );
            }
            let word = *params.get(index).ok_or(ttStatus::TT_ERROR_ARGUMENT)?;
            // A scalar is an `i32`: its low word, read as one.
            i64::from(word as u32 as i32)
        }
        GridTerm::Binary(op, a, b) => {
            let a = grid_eval(a, module, params)?;
            let b = grid_eval(b, module, params)?;
            match op {
                BOp::Add => a.checked_add(b).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Sub => a.checked_sub(b).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Mul => a.checked_mul(b).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Div => a.checked_div(b).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Mod => a.checked_rem(b).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Pow => a.checked_pow(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Max => a.max(b),
                BOp::Min => a.min(b),
                BOp::BitAnd => a & b,
                BOp::BitOr => a | b,
                BOp::BitXor => a ^ b,
                BOp::BitShiftLeft => a.checked_shl(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?).ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::BitShiftRight => a.checked_shr(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?).ok_or(ttStatus::TT_ERROR_GRID)?,
                _ => {
                    refuse!(ttStatus::TT_ERROR_GRID, "grid expression uses {op:?}, which has no grid evaluation");
                }
            }
        }
    };
    Ok(value)
}

/// Are every tensor parameter's handles live? A cached launch record is only
/// reused while the tensors it names exist; a launch after a free composes and
/// refuses through `args_for` as before. A handle never names a different
/// tensor later (`device::Interleaved`'s tombstone), so this is the one
/// refusal the cache could otherwise skip.
fn tensors_live(device: &Device, module: &Module, params: &[u64]) -> bool {
    module.params.iter().zip(params).all(|(kind, word)| match *kind {
        crate::compile::ParamKind::Tensor { .. } | crate::compile::ParamKind::TensorMut { .. } => device.interleaved_at(*word).is_some(),
        crate::compile::ParamKind::Scalar => true,
    })
}

/// The two argument arrays for one tile: a DRAM endpoint is a NoC coordinate,
/// and the reader on B and the writer on NC use opposite NoCs (tt-metal's
/// BRISC NoC #0, NCRISC NoC #1). The compute cores read the reader's array;
/// they never name a DRAM endpoint.
fn args_for(
    device: &Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
    tile: NocCoord,
    record: Option<&crate::program_cache::Record>,
) -> Result<[(Niu, Vec<u32>); 2], ttStatus> {
    let mut arrays = [(Niu::Noc0, Vec::new()), (Niu::Noc1, Vec::new())];
    // These are per launch, not per site: the reader and writer words differ
    // only in the NoC their DRAM endpoints name. The channel endpoints are
    // resolved once into the head, and a tensor contributes one base and one
    // page.
    let channel_bytes = device.dram_channel_bytes()?;
    let channels = device.dram_channel_ids()?;
    let tile_word = me_hi(tile);
    for (niu, args) in arrays.iter_mut() {
        args.reserve(crate::passes::mover::ARG_HEAD + module.params.len() * crate::passes::mover::INTERLEAVED_WORDS);
        // The collective tables: the sites every `expand` owns, and the
        // logical-to-physical coordinate map a rectangle or a neighbour is
        // named from. Neither depends on the tile, but both are per-tile
        // addresses staged in L1, so they ride with the launch arguments the
        // movers already read.
        // The channel endpoint table and count come first: one endpoint word
        // per channel, because every bank starts a tensor at the same base, so
        // the endpoint is the only per-bank word a launch needs, and it is one
        // table for the launch rather than one table per tensor. It sits at
        // the head's first word so the mover indexes it with `4 * bank`.
        let mut endpoints = [0u32; crate::passes::mover::MAX_BANKS];
        for (position, channel) in channels.iter().enumerate() {
            endpoints[position] = device.dram_hi(u64::from(*channel) * channel_bytes, *niu)?;
        }
        args.extend_from_slice(&endpoints);
        args.push(channels.len() as u32);
        // The record tag rides in the block: the fan-out carries it to the
        // workers with the arguments, and `load_module` compares it. A Quasar
        // launch has no DRAM record and never reads these words. The hi word
        // also carries a per-process tag in its free bits (above the packed
        // endpoint's x/y): L1 survives a board reset and a process death, so
        // a bare (endpoint, slot offset) tag collides across processes for
        // slot 0's record — measured as a stale program running a later
        // process's launch. The endpoint decode masks x/y, so the tag bits
        // are invisible to the DRAM read.
        let (record_hi, record_lo) = record.map_or((0, 0), |record| (record.endpoint | (process_tag() << 12), record.offset as u32));
        args.extend_from_slice(&[grid[0], grid[1], module.iface, tile_word, module.mcast_base, module.coords, grid[0], grid[1]]);
        debug_assert_eq!(args.len(), crate::passes::mover::ARG_RECORD_HI);
        args.push(record_hi);
        debug_assert_eq!(args.len(), crate::passes::mover::ARG_RECORD_LO);
        args.push(record_lo);
        for (index, kind) in module.params.iter().enumerate() {
            let word = params[index];
            let (crate::compile::ParamKind::Tensor { .. } | crate::compile::ParamKind::TensorMut { .. }) = *kind else {
                args.push(word as u32);
                args.push(0);
                continue;
            };
            // A tensor is one base, the same in every channel, and its page:
            // exactly what the mover's address arithmetic reads. Every DRAM
            // tensor is allocated striped, so the handle always names an
            // allocation; a tensor argument that is not one is refused, never
            // given a layout it does not have.
            let Some(layout) = device.interleaved_at(word) else {
                refuse!(
                    ttStatus::TT_ERROR_ARGUMENT,
                    "parameter {index} is tensor address {word:#x}, which is not a live interleaved DRAM allocation (freed handles name nothing)"
                );
            };
            // One base, the same in every channel, and the page size. The
            // bank, its endpoint and the in-bank offset are the mover's to
            // resolve from the head's table.
            args.push(layout.base);
            args.push(layout.page);
        }
    }
    Ok(arrays)
}

fn run_begin(device: &mut Device, module: &Module, params: &[u64], grid: [u32; 2], debug: bool) -> Result<Pending, ttStatus> {
    // Which programs this target can run: the card writes the unpacker's
    // tile-descriptor program tail, which `ttsim` refuses, so the compiler
    // emitted both sets and the launch picks one (`Module::silicon_cores`).
    let cores = if device.is_simulated() {
        &module.blackhole().cores
    } else {
        &module.blackhole().silicon_cores
    };
    let compute = cores.iter().any(|words| !words.is_empty());
    let mut timing = LaunchTiming::new(grid[0] * grid[1]);
    // The programs live in DRAM, written once per module (`program_cache`).
    // The descriptor below names the record; the dispatcher's B core moves the
    // programs into its own L1 the first time it sees this id. The host never
    // writes a program word into a tile again.
    //
    // The record is a host write to DRAM that a device core reads, so it is
    // written *before* the barrier below, not after it: the barrier is the only
    // thing that makes the host's posted writes visible to the NoC, and the
    // launch this function starts reads the record on its first generation.
    let mark = timing.started();
    let record = device.program_record(module, cores)?;
    timing.add("program record", mark);
    // The host's writes to DRAM are posted, so a launch that reads them must
    // flush first: tt-metal inserts its DRAM barrier before launching a kernel,
    // "to ensure metadata and data to compute on are committed" and because
    // "writes to device are not blocking unless strict TLB ordering is used"
    // (`Cluster::dram_barrier`, `tt_cluster.cpp:1021-1031`). The barrier is the
    // channel's own word, written and read back twice with different values
    // (`LocalChip::insert_host_to_device_barrier` -> `set_membar_flag`,
    // `local_chip.cpp:472-508`).
    //
    // Every channel, as tt-metal's `dram_barrier` does: it collects all DRAM
    // channels and inserts the barrier on each channel's DRAM core
    // (`tt_cluster.cpp:1201-1208` -> `LocalChip::dram_membar`,
    // `local_chip.cpp:446-476`), because a host write is posted and may land on
    // any bank after the launch reads it. An address is `channel *
    // CHANNEL_BYTES`, so the same word is written on each channel in turn.
    //
    // Only when this process has written DRAM since the last launch: the
    // barrier exists for posted host writes, and a launch with none has nothing
    // to flush. The kernel's own DRAM writes are ordered by its NoC requests.
    let mark = timing.started();
    if device.dram_dirty() {
        for flag in [BARRIER_SET, BARRIER_RESET] {
            for channel in device.dram_channels() {
                let at = u64::from(channel) * CHANNEL_BYTES + DRAM_BARRIER;
                device.dram_write(at, &flag.to_le_bytes())?;
                let mut back = [0u8; 4];
                let mut polls = 0u32;
                loop {
                    device.dram_read(at, &mut back)?;
                    if u32::from_le_bytes(back) == flag {
                        break;
                    }
                    polls += 1;
                    if polls == BARRIER_POLLS {
                        refuse!(
                            ttStatus::TT_ERROR_DEVICE,
                            "the DRAM barrier word at offset {DRAM_BARRIER:#x} of channel {channel} still reads {:#010x}, not {flag:#010x}: the host's writes are not reaching that channel",
                            u32::from_le_bytes(back)
                        );
                    }
                }
            }
        }
        device.mark_dram_clean();
    }
    timing.add("dram barrier", mark);

    // The logical grid the module asks for, as physical tiles, row-major. Each
    // tile's logical coordinate is what `grid.x`/`grid.y` read. The mapping is
    // fixed for the open chip, so a repeat grid clones the resolved list
    // instead of resolving every tile again (`device::tiles_for`).
    let tiles = device.tiles_for(grid)?;
    // Which processors the launch starts. Only RISCV B reads it: it starts the
    // reader's and the writer's cores and the three Tensors threads itself.
    let mut enables = 0u32;
    if !module.reader().is_empty() {
        enables |= mailbox::launch::ENABLE_B;
    }
    if !module.writer().is_empty() {
        enables |= mailbox::launch::ENABLE_NC;
    }
    for (thread, words) in cores.iter().enumerate() {
        if !words.is_empty() {
            enables |= ROLE_ENABLE[thread];
        }
    }

    // The CB interface is host state: tt-metal's
    // `setup_local_cb_read_write_interfaces` writes each `LocalCBInterface`
    // before the roles start, and every mover and compute role reads its CB
    // pointers from there. Bytes, not tt-metal's 16-byte units (`riscv::cb`).
    // The words are identical on every tile, and each tile's B installs them
    // from its own copy before it starts the roles (`firmware/src/dispatch.rs`,
    // tt-metal's worker firmware does the same): a launch carries the template
    // once per module instead of the table per tile per launch, because a role
    // advances the CB pointers in it.
    let interface = &module.iface_words;
    let args_words = module.args_words as usize;
    if debug {
        eprintln!(
            "launch: grid {}x{} cbs {} iface {} words at {:#x} (pristine {:#x}) args_words {} \
             reader {} writer {} cores {:?} program_end {:#x}",
            grid[0],
            grid[1],
            module.cbs.len(),
            interface.len(),
            module.iface,
            iface_pristine(module),
            args_words,
            module.reader().len(),
            module.writer().len(),
            module.blackhole().cores.iter().map(Vec::len).collect::<Vec<_>>(),
            module.program_end,
        );
    }
    if args_words as u32 > crate::device::RING_MAX_ARGS_WORDS {
        refuse!(
            ttStatus::TT_ERROR_TOO_MANY_PARAMETERS,
            "the launch declares {args_words} argument words, more than the {} a ring slot carries",
            crate::device::RING_MAX_ARGS_WORDS,
        );
    }
    // The root is the grid's first tile. The worker set is not built here:
    // the launch message carries the grid, and the dispatcher derives every
    // worker from the module's coordinate map (`firmware/src/dispatch.rs`,
    // `fan_pass`).
    let root = endpoint_of(tiles[0].1);
    // The tile whose B fans the next launch out from: the grid's first tile,
    // whose B is resident like every other tile's. It costs no tile of the
    // grid, which is the point -- tt-metal's dispatcher takes a whole column,
    // because its dispatch core is a full-time ring processor and cannot also
    // compute.
    let dispatcher = tiles[0].1;
    let fingerprint = module.hash.rotate_left(17) ^ (u64::from(grid[1]) << 32) ^ u64::from(grid[0]);
    // The device-wide ring is one region at the staging base; a module needs
    // its argument width to fit the installed slots, and a module with
    // multicast sites needs those L1 tables staged beside its programs. Those
    // tables are host-written once, outside the DRAM record, so the ring may
    // carry such a module only when it is the module that staged them
    // (`ring.module`); another module over the same ring has no sites of its
    // own. The coordinate table is in the DRAM record and `load_module` reads
    // it per module, so it does not tie the ring to a module. The grid is
    // *not* part of the test: a tile's
    // descriptor names its own coordinate and the root, so the same installed
    // ring carries every grid over tiles that are already configured. A grid
    // that reaches a tile not yet configured stages that tile once, in the
    // loop below.
    // A module switch is the ring's slot tag, not a re-install: the tile's B
    // reads the new record and points its own descriptor at the programs
    // (`firmware/src/dispatch.rs::load_module`). The slot's layout is the
    // installed ring's, so a module fits it when its argument width does.
    let compatible = |ring: crate::device::Ring| (args_words as u32) == ring.args_words && (module.mcast_sites == 0 || ring.module == fingerprint);
    let ring_reuse = device.ring().is_some_and(compatible);
    // Only one full installation's ring/descriptor may exist at a time. A
    // different width or grid replaces it once every queued slot has finished:
    // the host waits for the slot's done word (tt-metal's host waits for the
    // launch's go signal before it reuses a launch-message slot), so a module
    // that follows another installation is never refused.
    let ring = if ring_reuse {
        let ring = device.ring().expect("ring_reuse requires an installed ring");
        if debug {
            eprintln!(
                "[launch] ring cached: dispatcher ({}, {}) base {:#x} depth {} stride {} args_words {} head {}",
                ring.dispatcher.x(),
                ring.dispatcher.y(),
                ring.base,
                ring.depth,
                ring.stride,
                ring.args_words,
                device.ring_head(),
            );
        }
        ring
    } else {
        if let Some(previous) = device.ring() {
            device.select(previous.dispatcher);
            let mb = mailbox::launch::Mailbox::b();
            if debug {
                eprintln!(
                    "[launch] previous ring: dispatcher ({}, {}) base {:#x} depth {} stride {} args_words {} head {}",
                    previous.dispatcher.x(),
                    previous.dispatcher.y(),
                    previous.base,
                    previous.depth,
                    previous.stride,
                    previous.args_words,
                    device.ring_head(),
                );
            }
            let mut outstanding = Vec::new();
            // Only the slots this installation filled can be outstanding.
            // Nothing zeroes a ring slot at install, so a slot the host never
            // published still holds some previous process's generation and
            // done words; waiting on those would wait for a consumer that no
            // longer exists. `ring_head` is the number of fills since the ring
            // was installed.
            let filled = device.ring_head().min(previous.depth);
            for slot in 0..filled {
                // What this host filled the slot with is its own record; the
                // slot's generation word is the last word of a record whose
                // width is the module's, so it is not read back to find out.
                let Some(generation) = device.unacked_slot(slot) else {
                    continue;
                };
                let done = device.read32(u64::from(ring_done_at(previous, slot)))?;
                if debug {
                    eprintln!(
                        "[launch] previous slot {slot}/{}: done_at {:#x} generation {generation} done {done}{}",
                        previous.depth,
                        ring_done_at(previous, slot),
                        if generation != done { " -> awaiting the consumer" } else { "" },
                    );
                }
                if generation != done {
                    outstanding.push((slot, generation, done));
                }
            }
            let outstanding_count = outstanding.len();
            for (slot, generation, done) in outstanding {
                // Bounded: `await_done` reports a panicked consumer at once and
                // otherwise gives up inside its launch budget (400_000 simulated
                // cycles, or SILICON_LAUNCH_TIMEOUT on the card). The message
                // names the slot, both counters and the module that needs the
                // ring, so a failed wait is a bug report, not a silent hang.
                eprintln!(
                    "libskamandros: installing module {:#x}: waiting for tile ({}, {}) ring slot {slot} generation {generation} (done word {done}); {} slot(s) outstanding on the previous ring",
                    module.hash,
                    previous.dispatcher.x(),
                    previous.dispatcher.y(),
                    outstanding_count,
                );
                let started = std::time::Instant::now();
                if let Err(status) = device.await_done(mb, ring_done_at(previous, slot), generation, None) {
                    eprintln!(
                        "libskamandros: {status}: module {:#x} cannot install on the ring of tile ({}, {}): slot {slot} generation {generation} was never acknowledged (done word {done}) after {:?}",
                        module.hash,
                        previous.dispatcher.x(),
                        previous.dispatcher.y(),
                        started.elapsed(),
                    );
                    return Err(status);
                }
            }
        }
        let ring = crate::device::Ring {
            dispatcher,
            base: crate::device::ring_base() as u32,
            depth: crate::device::RING_DEPTH,
            // One stride for every module, so a slot lands where the installed
            // B already looks (`device::RING_SLOT_BYTES`): the ring is a device
            // structure, not a per-module one.
            stride: crate::device::RING_SLOT_BYTES,
            // The record's width, and therefore the generation's offset, is
            // fixed per ring: the card must find a slot's generation before it
            // trusts any of the slot's own words. A module of a different width
            // needs a new ring, which `compatible` refuses.
            args_words: args_words as u32,
            module: fingerprint,
        };
        if debug {
            eprintln!(
                "[launch] ring install: dispatcher ({}, {}) base {:#x} depth {} stride {} args_words {} grid {}x{}",
                ring.dispatcher.x(),
                ring.dispatcher.y(),
                ring.base,
                ring.depth,
                ring.stride,
                ring.args_words,
                grid[0],
                grid[1],
            );
        }
        ring
    };
    // The ring at the block's base, then the dense programs.
    let mark = timing.started();
    let program_base = ring.base + crate::device::ring_bytes(ring.args_words);
    let slots = program_slots_at(module, cores, program_base)?;
    // The absolute address and length of each role program, so a traced pc is
    // looked up in the encoded listing (`SKAM_DEBUG=5`) as `(pc - base) / 4`, and
    // a pc window is read without grepping the instruction word.
    if debug && crate::passes::debug::debug_at(crate::passes::debug::DEBUG_RAW) {
        let lengths = [
            module.reader().len(),
            module.writer().len(),
            module.setup().len(),
            cores[0].len(),
            cores[1].len(),
            cores[2].len(),
        ];
        eprintln!("--- placed programs ---");
        for (name, (slot, len)) in ["reader", "writer", "setup", "unpack", "math", "pack"].into_iter().zip(slots.iter().zip(lengths)) {
            eprintln!("{name} {slot:#x}..{:#x} ({len} words)", slot + (len as u32) * 4);
        }
    }
    timing.add("slot plan", mark);
    // The dense staging area must end before the data arena.
    let packed = crate::device::packed_programs(&[
        module.reader().len(),
        module.writer().len(),
        module.setup().len(),
        cores[0].len(),
        cores[1].len(),
        cores[2].len(),
    ])?;
    let staging_end = program_base + crate::device::STAGE_MIN.max(packed);
    if staging_end > module.program_end {
        fail!(
            ttStatus::TT_ERROR_PROGRAM_AREA_SIZE,
            "ring {} bytes at {:#x} plus {} bytes of dense staging ends at {staging_end:#x}, past the data arena at {:#x}",
            crate::device::ring_bytes(ring.args_words),
            ring.base,
            crate::device::STAGE_MIN.max(packed),
            module.program_end,
        )
    }
    // A new installation starts its ring at slot 0; a reuse keeps the ring and
    // its descriptors, and only a tile this grid reaches for the first time is
    // configured below.
    if !ring_reuse {
        device.reset_ring();
        // A replacement ring stages a different descriptor shape, so no tile
        // is known to hold the unified one.
        device.forget_configured();
    }
    timing.add("stage slots", mark);

    // The five executor images are written once, on the dispatcher tile, and
    // copied from there to every other tile over the NoC before any worker is
    // released (`device::start_executors`). The per-tile staging below writes
    // only the config beside them.
    // A reused ring over a grid whose every tile is already configured has no
    // tile to stage, so the per-tile walk is skipped whole rather than
    // re-checked 120 times; `all_configured` remembers the grid it answered
    // true for, so a repeat launch costs one comparison.
    let skip_staging = ring_reuse && device.all_configured(grid, &tiles);
    let mark = timing.started();
    #[cfg(feature = "firmware")]
    if device.arch() == crate::device::Architecture::Blackhole && !skip_staging {
        let workers: Vec<NocCoord> = tiles.iter().skip(1).map(|(_, tile)| *tile).collect();
        device.note_executor_images(dispatcher, &workers);
    }
    timing.add("executor images", mark);

    // Every tile is staged. Then the grid is started from one tile, which fans
    // the launch out over the NoC to the rest (`firmware/src/dispatch.rs`).

    for (index, ((x, y), tile)) in tiles.iter().enumerate() {
        if skip_staging {
            break;
        }
        // A tile whose descriptor and launch messages are already the unified,
        // grid-independent shape takes no host store for this launch. That is
        // the per-site cost going to zero: the launch is one root message and
        // the root fans the tile out over the NoC.
        if ring_reuse && device.is_configured(*tile) {
            continue;
        }
        let mark = timing.started();
        device.select(*tile);
        // The staging cache describes memory the host is the only writer of,
        // but the dispatcher and the movers write their own words: a fresh
        // installation forgets this tile's cache first.
        device.forget_staged(0, u64::MAX);
        // A replacement rewrites the slot layout and the descriptor in place.
        // `RING_BASE` is a device constant, so the base store at the end of the
        // install does not turn the previous ring off on the way in: B keeps
        // polling the previous width's generation offset inside the slot the
        // host is now rewriting, and a torn word there is a launch it consumes
        // and a record read it cannot make (panic code 0x10). Turn the ring off
        // first, after the outstanding slots are acknowledged above; the
        // install turns it on once every word is in.
        if !ring_reuse && *tile == dispatcher {
            device.write32(crate::device::dump_word(DESC_RING_BASE), 0)?;
            device.l1_fence()?;
        }
        // This core's logical coordinate, host-written like tt-metal's
        // `core_info`: `%x = grid.x` and `%y = grid.y` read it.
        device.stage_words(u64::from(crate::kernel::CORE_INFO), &[*x, *y])?;
        // The mover's `USABLE` mailbox: the chip's `ENABLED_GDDR` word, in the
        // compacted logical channel numbering its decoder uses
        // (`tt_isa::arch::blackhole::dm::Descriptor::decode`). The mover reads it once when it
        // starts, so it lands before the executor is released.
        let mask = device.dram_mask();
        device.stage_words(tt_isa::arch::blackhole::dm::USABLE, &[mask])?;
        timing.add("tile core config", mark);
        // The two words a booting B reads before the host can stage anything
        // else: its launch generation and the descriptor's `RING_BASE`. L1 still
        // holds the previous process's words, and a stale non-zero generation is
        // a launch B replays, while a stale `RING_BASE` makes a ring that has not
        // been staged look installed. Both are cleared before the executor is
        // released (`start_executors` clears the whole launch message again,
        // after `RUNNING`); the real descriptor is staged below, with the ring's
        // own words written first.
        let boot_mb = mailbox::launch::Mailbox::b();
        let mark = timing.started();
        device.write32(boot_mb.generation(), 0)?;
        device.write32(crate::device::dump_word(DESC_RING_BASE), 0)?;
        timing.add("tile boot clears", mark);
        // Both stores are posted, and B is released by `start_executors` below:
        // the barrier is what makes the clear the word B reads, not a store still
        // on its way to the tile.
        let mark = timing.started();
        device.l1_barrier()?;
        timing.add("tile boot barrier", mark);
        let mark = timing.started();
        if compute {
            device.release_tensix_backend()?;
        }
        timing.add("tile backend release", mark);
        let mark = timing.started();
        device.start_executors()?;
        timing.add("tile start executors", mark);
        let mark = timing.started();
        let [args, writer_args] = args_for(device, module, params, grid, *tile, Some(&record))?.map(|(_, v)| v);
        // The two arrays of this launch's slot: the device-wide ring.
        let slot_zero = ring_slot_at(ring, 0);
        let reader_at = slot_zero;
        let writer_at = slot_zero + crate::device::slot_writer_offset(args_words as u32);
        // Both arrays before the first core starts, not only as a side effect of
        // a mover run. Staged: a repeat launch writes only the words that differ.
        device.write_words(u64::from(reader_at), &args)?;
        device.write_words(u64::from(writer_at), &writer_args)?;
        timing.add("tile args", mark);
        // The ring's own words before the descriptor that turns the ring on.
        // Nothing is zeroed: a slot's generation word is only read once the
        // host publishes that slot (B's read pointer reaches it only after the
        // host wrote the slot's record, whose last word is the generation),
        // so a stale generation is never consumed. The generation the host
        // writes into slot 0 is made higher than every done word the
        // dispatcher's ring still holds (`seed_generation` below), so a stale
        // done word can never satisfy the await that follows. Only slot 0's
        // record tag is staged here, before `RING_BASE` makes the ring visible.
        let mark = timing.started();
        // The whole slot header: module tag, a zero generation (written last,
        // after `RING_BASE`), and the grid the dispatcher derives its worker
        // set from.
        device.write_words(u64::from(ring_header_at(ring, 0)), &[record.endpoint, record.offset as u32, 0, grid[0], grid[1], 0, 0, 0])?;
        // The descriptor below turns the ring on, and the tag is ordered before
        // it by the fence before `RING_BASE` below: no host poll is needed for B
        // to see the tag first.
        timing.add("tile tag", mark);
        // The descriptor: the tiles this one fans out to, the width of the
        // argument blocks, the setup program, and the address of the pristine
        // CB interface table. It lives in B's dump block, which its executor
        // never writes (`firmware/src/dispatch.rs` has the same field numbers).
        let mark = timing.started();
        // The root reports to nobody; every other tile reports to it. The
        // worker set itself is the dispatcher's, from the grid and the map.
        let parent = if index == 0 { 0u32 } else { root };
        let mut desc = vec![0u32; DESC_FIELDS as usize];
        desc[DESC_DISPATCHER as usize] = parent;
        // `DESC_RING_BASE` is not part of this block: it is written once,
        // after the slot generations are cleared, the fence and the publish
        // store below. Staging it here turned the ring on a block write early,
        // and on the card (whose L1 still holds the previous process's words)
        // B consumed a stale slot generation before the clear, advanced its
        // read pointer past slot 0, and never wrote the done word the host
        // awaited. The sim's zeroed L1 cannot show it.
        desc[DESC_RING_DEPTH as usize] = ring.depth;
        desc[DESC_RING_STRIDE as usize] = ring.stride;
        desc[DESC_RING_WRITER_OFFSET as usize] = crate::device::slot_writer_offset(args_words as u32);
        // A fresh installation starts B's read pointer at zero: it is what
        // tells B the next slot is slot 0.
        desc[DESC_RING_RPTR as usize] = 0;
        desc[DESC_PROGRAM_BASE as usize] = program_base;
        // The resident tag is zeroed so a fresh installation reloads the
        // programs even if they happen to be the ones already in L1. The card
        // owns these words at run time (`load_module` writes them), so the
        // staged-write cache's copy is not what the tile holds; a ring
        // replacement must write them or the card believes it is still running
        // the previous module.
        desc[DESC_RESIDENT_HI as usize] = 0;
        desc[DESC_RESIDENT_LO as usize] = 0;
        // The ring's own publish store below is the only writer of
        // `DESC_RING_BASE`: the block is staged before the slot generations are
        // cleared and before the fence, so a ring turned on here would be read
        // against the previous process's slots.
        debug_assert_eq!(desc[DESC_RING_BASE as usize], 0, "the descriptor block must not turn the ring on; the publish store does");
        device.stage_words(crate::device::dump_word(0), &desc)?;
        // Every word B itself writes in the descriptor must be zeroed
        // uncached, not just staged: the staged cache believes the device
        // holds the staged zero, but B's own puts (resident tag, ring read
        // pointer, slot tag) moved those words, so a staged zero that
        // matches the cache is never rewritten — a stale read pointer or
        // tag then desyncs B's slot scan from the host's fill order
        // (measured: parallel-launch dispatcher alignment refusals from a
        // torn/stale slot tag).
        for word in [
            DESC_RESIDENT_HI,
            DESC_RESIDENT_LO,
            DESC_RING_RPTR,
            DESC_MODULE_ID,
            DESC_RECORD_HI,
            DESC_RECORD_LO,
        ] {
            device.write32_uncached(crate::device::dump_word(word), 0)?;
        }
        timing.add("tile descriptor", mark);
        // The ring is enabled by its own store, after the block and the ring's
        // own words are committed. B's idle loop reads `RING_BASE` and only then
        // `RING_DEPTH`/`RING_STRIDE`, and a 96-byte block write may be observed
        // half-landed; the depth and stride a stale L1 holds there are the
        // previous process's, which would make B scan words that are not slots.
        // One 4-byte store turns the ring on, and everything it turns on is this
        // installation's.
        let mark = timing.started();
        // Clear every slot's generation word *before* the ring is visible. L1
        // still holds whatever the previous installation left at these offsets,
        // and the consumer reads a slot's generation as soon as its read pointer
        // names it; a stale word must not be queued work. The offset follows the
        // record's layout, so every slot's word is cleared rather than slot 0's
        // alone.
        if index == 0 {
            for slot in 0..ring.depth {
                device.write32(u64::from(ring_generation_at(ring, slot)), 0)?;
            }
        }
        // `RING_BASE` turns the ring on. One read of the descriptor word it
        // overwrites is the fence for the block, the slot tag and the cleared
        // generation words staged above, so B cannot see `RING_BASE` while any
        // of them is in flight.
        device.l1_fence()?;
        device.write32(crate::device::dump_word(DESC_RING_BASE), ring.base)?;
        // The staged-word cache still says word 11 is the block's zero.
        device.forget_staged(crate::device::dump_word(DESC_RING_BASE), 4);
        timing.add("tile descriptor publish", mark);
        // The semaphore setup is loaded from the module's DRAM record with the
        // other programs; the descriptor names its slot, and B runs it on T0
        // before it starts the roles, as BRISC initialises the semaphores
        // before it releases the TRISCs. It runs on every launch, not once per
        // tile: a launch does not necessarily leave every semaphore at the
        // value the setup wrote, and re-initialising is what puts the next
        // launch's deadlock back (skipping it measured a kernel ~20% slower, as
        // well as relying on an end state no code guarantees).

        let mark = timing.started();
        // The pristine interface table is not staged either: it is part of the
        // module's DRAM record, and the dispatcher writes it beside the
        // programs (`firmware/src/dispatch.rs`, `load_module`).
        // The multicast sites' kernel semaphores: every tile starts with the
        // credit and data words at zero and the four-byte semaphore at one.
        // They return to that state after a launch that ran to completion (the
        // sender drains its credits, the receivers clear their data words), so
        // this is staged once with the programs, not rewritten per launch.
        if module.mcast_sites != 0 {
            // `arrive`, `credit`, `ret` start at zero and `one` at one; the
            // rest of the block is the geometry's scratch.
            let site_words = (crate::kernel::McastSite::BYTES / 4) as usize;
            let mut words = Vec::with_capacity(module.mcast_sites as usize * site_words);
            for _ in 0..module.mcast_sites {
                let mut site = vec![0u32; site_words];
                site[(crate::kernel::McastSite { base: 0 }.one() / 4) as usize] = 1;
                words.extend_from_slice(&site);
            }
            device.stage_words(u64::from(module.mcast_base), &words)?;
            // The coordinate map is in the module's DRAM record now and is
            // loaded with the programs (`load_module`); the host stages only
            // the multicast sites.
        }
        timing.add("tile tables", mark);

        let mark = timing.started();
        // Name every program of the launch. The words themselves come from the
        // module's DRAM record (`firmware/src/dispatch.rs`, `load_module`); the
        // host writes only where they go and what they read. B is dispatched
        // once and starts the enabled cores itself; the reader on B and the
        // writer on NC therefore run with the compute cores, not before or
        // after them.
        if !module.reader().is_empty() {
            device.prepare(mailbox::launch::Mailbox::b(), slots[SLOT_READER as usize], module.reader().len() as u32, reader_at)?;
        }
        if !module.writer().is_empty() {
            device.prepare(mailbox::launch::Mailbox::nc(), slots[SLOT_WRITER as usize], module.writer().len() as u32, writer_at)?;
        }
        for (thread, words) in cores.iter().enumerate() {
            if words.is_empty() {
                continue;
            }
            stage_at(device, thread, slots[ROLE_SLOT[thread] as usize], words, reader_at, module.program_end)?;
        }
        // B's launch message, on every tile: the host names the reader here,
        // and the generation below is the only word a launch writes. The
        // dispatcher never rewrites it, so a tile started over the NoC runs the
        // same message the host staged.
        let mb = mailbox::launch::Mailbox::b();
        let (text, words) = if module.reader().is_empty() {
            (0, 0)
        } else {
            (slots[SLOT_READER as usize], module.reader().len() as u32)
        };
        device.prepare(mb, text, words, reader_at)?;
        device.stage_words(mb.enables(), &[enables])?;
        timing.add("tile prepares+enables", mark);
        device.note_configured(*tile);
    }
    timing.lap("install loop overhead");
    if trace_enabled() {
        configure_trace(device, &tiles)?;
    }
    // A reused ring needs no grid start at all: the root is already installed,
    // and this launch only names the grid's workers and count before the ring
    // slot carries it. Both stores are on the root, so the host cost is one
    // site's, not one per site, and the fan-out writes every worker's arguments
    // and generation over the NoC.
    if ring_reuse {
        device.select(dispatcher);
        timing.finish("grid prepare");
        // The ring is reused, so nothing of this module is staged -- but the
        // *plan* on these tiles is this module's (the cbs and interface tables
        // were written by the loop above), and a bulk host transfer must stage
        // above it. Recording it here and not only on the path below is the
        // fix for the phase-8 class: a reused ring skipped this call, so a
        // download kept the *previous* module's base and landed inside this
        // one's arena (the band's 0x51400 against a plan ending at 0x58660),
        // overwriting the cbs and the pristine interface table the firmware
        // does not re-read on a same-module relaunch.
        device.note_staging(module.staging_at, module.staging_bytes, module.program_end, module.hash);
        return dispatch_launch(device, module, params, grid, dispatcher, record, ring, debug);
    }
    // Every tile is staged: start the grid from the root and join it through
    // the slot's done word.
    device.select(dispatcher);
    if debug {
        eprintln!("libskamandros: staging launch from root ({}, {}): grid {}x{}", dispatcher.x(), dispatcher.y(), grid[0], grid[1],);
    }
    // Every program, argument word and descriptor of every tile is staged; the
    // generation is the store that lets B read this tile's, and each tile's own
    // fence before `RING_BASE` ordered its staging. No host poll stands between
    // the last tile's staging and the root's start.
    let pending = {
        // Slot 0 is this installation's launch: its generation word is the
        // signal, and the host hears back through its done word.
        //
        // A stale done word can only make that await pass early if it
        // equals the generation about to be written. Generations are
        // device-wide and monotonic within a process, but a reopen starts
        // the counter again over L1 that still holds the previous
        // process's done words, so the counter is raised above every one
        // of them first. Twenty-four reads once, instead of zeroing 48
        // words on every tile.
        let mut seen = 0u32;
        for slot in 0..ring.depth {
            seen = seen.max(device.read32(u64::from(ring_done_at(ring, slot)))?);
        }
        device.seed_generation(seen);
        let generation = device.next_generation();
        if debug {
            eprintln!(
                "[launch] install slot 0/{}: generation_at {:#x} done_at {:#x} -> generation {generation}",
                ring.depth,
                ring_generation_at(ring, 0),
                ring_done_at(ring, 0),
            );
        }
        // The generation words were cleared before `RING_BASE` became
        // visible; the fence flushes the staged argument, tag and descriptor
        // and the publication is the slot 0 generation written after it.
        device.l1_fence()?;
        device.write32(u64::from(ring_generation_at(ring, 0)), generation)?;
        device.l1_fence()?;
        device.advance_ring(1);
        crate::device::note_launch(crate::device::LaunchRecord {
            seq: 0,
            module: module.hash,
            grid,
            tile: (dispatcher.x(), dispatcher.y()),
            slot: 0,
            generation,
            reuse: false,
        });
        device.note_slot_filled(0, generation);
        Pending::slot(dispatcher, ring_done_at(ring, 0), generation, 1, 0)
    };
    // A launch of this module can now be fanned out on the card: every tile has
    // its descriptor, its arguments and its interface template; the programs
    // come from the module's DRAM record on the first generation.
    device.note_ring(ring);
    device.note_staging(module.staging_at, module.staging_bytes, module.program_end, module.hash);
    if debug {
        eprintln!("[launch] install done: {} tiles, ring staged, head {}", tiles.len(), device.ring_head(),);
    }
    timing.finish("install submit");
    Ok(pending)
}

/// A repeat launch of a module this device has already staged: one generation
/// written into the next ring slot of the dispatcher tile's B, and the host
/// hears back through that slot's done word.
///
/// The host writes only that slot's argument arrays; the dispatcher patches
/// each worker's own coordinate word in, writes the blocks over the NoC and
/// then the worker's generation, and joins them all before it acknowledges
/// (`firmware/src/dispatch.rs`). Nothing else changes between two launches of
/// the same module: the programs, the roles' launch messages, the CB interface
/// template and the descriptor are resident. A depth of one is a module whose
/// launches do not use the ring; its single slot is started through B's
/// mailbox, exactly as before.
fn dispatch_launch(
    device: &mut Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
    dispatcher: NocCoord,
    record: crate::program_cache::Record,
    ring: crate::device::Ring,
    debug: bool,
) -> Result<Pending, ttStatus> {
    device.select(dispatcher);
    if debug {
        eprintln!("libskamandros: launch fanned out from tile ({}, {}) over {} tiles", dispatcher.x(), dispatcher.y(), grid[0] * grid[1]);
    }
    let mut timing = LaunchTiming::new(grid[0] * grid[1]);
    let writer = crate::device::slot_writer_offset(module.args_words);
    let depth = ring.depth;
    let mb = mailbox::launch::Mailbox::b();
    let slot = device.ring_head() % depth;
    let tag_at = ring_header_at(ring, slot);
    let done_at = ring_done_at(ring, slot);
    if debug {
        eprintln!(
            "[launch] ring slot {slot}/{depth}: tag_at {tag_at:#x} done_at {done_at:#x} head {} base {:#x} stride {}",
            device.ring_head(),
            ring.base,
            ring.stride,
        );
    }
    // The slot is reusable only once the card has finished the launch that
    // filled it. A full ring is made to drain, not refused: the host waits for
    // the oldest slot's done word (tt-metal's host waits for the go signal /
    // buffer credit), bounded, and a consumer that never acknowledges is
    // reported with this slot, its generation and both ring pointers.
    //
    // A slot this installation has not filled yet is not waited for: its
    // generation and done words are a previous process's (nothing zeroes them
    // at install), the host overwrites them before publishing the slot, and B
    // never reads an unpublished slot. `ring_head` counts the fills since the
    // ring was installed, so the first `depth` fills are always free.
    // A slot whose launch this host filled and already waited for is free: the
    // two generations the host keeps agree, so there is nothing to read. Only
    // a slot still in flight (a `Pending` the caller has not awaited) needs the
    // device: wait on its known generation, one word, not a scan of the slot.
    //
    // A slot not filled since the ring was installed is free too: the install
    // cleared the generation words and B's read pointer starts at 0, so the
    // first `depth` fills never read the device.
    if let Some(previous) = device.unacked_slot(slot) {
        let started = std::time::Instant::now();
        eprintln!(
            "libskamandros: launch of module {:#x}: ring slot {slot} of {depth} still holds generation {previous}; waiting for the dispatcher (read pointer {})",
            module.hash,
            device.read32(crate::device::dump_word(DESC_RING_RPTR))?,
        );
        if let Err(status) = device.await_done(mb, done_at, previous, None) {
            eprintln!(
                "libskamandros: {status}: module {:#x} cannot reuse ring slot {slot} of {depth}: generation {previous} was never acknowledged (read pointer {}) after {:?}",
                module.hash,
                device.read32(crate::device::dump_word(DESC_RING_RPTR))?,
                started.elapsed(),
            );
            return Err(status);
        }
        device.note_slot_acked(slot, previous);
    }
    timing.lap("reuse check");
    let record_at = ring_header_at(ring, slot);
    // One launch record: the reader and writer arrays, then the module tag and
    // the generation. Its bytes do not change between launches of the same
    // module, parameters, grid and dispatcher (the dispatcher patches every
    // worker's coordinate on the card), so the composed image is kept as the
    // exact bytes the window write sends and only the generation word differs.
    // A freed tensor's handle is never reused and a cached image is only used
    // while every tensor it names is live, so a launch after a free still
    // composes and refuses through `args_for`.
    let mark = timing.started();
    let generation = device.next_generation();
    // The generation is the record's last word: the same store publishes the
    // kernel address, the grid and the arguments.
    let generation_at = crate::wire::ring_record_bytes_max() as usize - 4;
    let cached = if tensors_live(device, module, params) {
        device.cached_slot_image(module.hash, params, grid, dispatcher)
    } else {
        None
    };
    let bytes = match cached {
        Some(bytes) => bytes,
        None => {
            let [args, writer_args] = args_for(device, module, params, grid, dispatcher, Some(&record))?.map(|(_, v)| v);
            // One launch record: the header (module tag, a zero generation
            // patched per launch, and the grid), then the two argument arrays
            // with the reader's padding to the writer's offset.
            let mut words = Vec::with_capacity((crate::device::RING_HEADER_BYTES + 2 * writer) as usize / 4);
            words.extend_from_slice(&[record.endpoint, record.offset as u32, 0, grid[0], grid[1], 0, 0, 0]);
            words.extend_from_slice(&args);
            words.resize(8 + writer as usize / 4, 0);
            words.extend_from_slice(&writer_args);
            // The composed image goes to the cache as an `Arc` and to this
            // launch's window write as the same shared bytes: a repeat launch
            // of this tuple clones the refcount, not the record.
            let bytes: Arc<[u8]> = Arc::from(words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            device.note_slot_image(module.hash, params, grid, dispatcher, bytes.clone());
            bytes
        }
    };
    // The generation word publishes the record. It sits at the constant
    // ring-max offset (`ring_record_bytes_max`, tt-metal's `launch_msg_t`
    // is a compile-time struct — B finds it before trusting any slot word),
    // past this module's own arrays; the padding between is never written
    // or read. The prefix lands first (strict UC writes, in order), then
    // the generation store: B seeing the generation implies the header
    // landed. (WC posted writes drain out of order across WC buffers —
    // measured: parallel-suite dispatcher alignment refusals from a torn
    // slot tag, src%64=35.)
    timing.add("dispatcher args", mark);
    let written = device.ring_head() + 1;
    timing.lap("record prepare");
    device.write_record(u64::from(record_at), &bytes)?;
    timing.lap("record window");
    device.l1_fence()?;
    device.write32(u64::from(record_at) + generation_at as u64, generation)?;
    device.advance_ring(1);
    timing.finish("cached submit");
    // The trail entry for this launch, so a report can name the kernel a
    // launch was running when it stopped answering.
    crate::device::note_launch(crate::device::LaunchRecord {
        seq: 0,
        module: module.hash,
        grid,
        tile: (dispatcher.x(), dispatcher.y()),
        slot,
        generation,
        reuse: true,
    });
    device.note_slot_filled(slot, generation);
    Ok(Pending::slot(dispatcher, done_at, generation, written, slot))
}

/// The enables bit of each role, in thread order.
const ROLE_ENABLE: [u32; 3] = [mailbox::launch::ENABLE_T0, mailbox::launch::ENABLE_T1, mailbox::launch::ENABLE_T2];

/// Place `words` in `thread`'s launch program slot and name it in that role's
/// launch message, with no generation: RISCV B writes the one that starts it.
/// [`stage_role`], at an explicit program-block address.
fn stage_at(device: &mut Device, thread: usize, text: u32, words: &[u32], args_at: u32, program_end: u32) -> Result<(), ttStatus> {
    // The only limit is the module's kernel config block: a role's program may
    // use every byte between its address and the launch arguments.
    let room = u64::from(program_end - text);
    if words.is_empty() || 4 * words.len() as u64 > room {
        refuse!(
            ttStatus::TT_ERROR_ROLE_PROGRAM_SIZE,
            "role {thread}'s program is {} words ({} bytes), but {room:#x} bytes separate {text:#x} from the launch arguments",
            words.len(),
            4 * words.len()
        );
    }
    let mb = mailbox::launch::Mailbox::of(thread as u32);
    // The words are the module's DRAM record's; only the launch message is
    // written here.
    // The role's configuration words are host state the executor never
    // touches, so staging them costs nothing on a repeat launch.
    for (at, value) in [
        (mb.thread_index(), thread as u32),
        (mb.dst_access_fmt(), 0),
        (mb.dump_row_first(), 0),
        (mb.dump_row_count(), 0),
        (mb.trace(), u32::from(trace_enabled())),
        (mb.push_window(), 0),
        (mb.mop_cfg_valid(), 0),
    ] {
        device.stage_words(at, &[value])?;
    }
    // `status` is written by the executor at start and finish, so clearing it
    // is a direct write the staging cache must not remember.
    device.write32(mb.status(), 0)?;
    device.prepare(mb, text, words.len() as u32, args_at)
}

/// This tile's NOC address-high word: the coordinate packed as `x | y << 6`.
/// A per-process random tag for record hi words (bits 12..32; the endpoint's
/// x/y fields occupy the low 12). Distinct across processes on the same
/// board, so a resident record from a dead process never compares equal.
fn process_tag() -> u32 {
    static TAG: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TAG.get_or_init(|| {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let mixed = nanos ^ (u64::from(std::process::id()) << 32) ^ (&TAG as *const _ as u64);
        ((mixed ^ (mixed >> 32)) & 0xFFFFF) as u32
    })
}

fn me_hi(tile: NocCoord) -> u32 {
    (tile.x() as u32 & 0x3F) | ((tile.y() as u32 & 0x3F) << 6)
}

fn lock() -> Result<std::sync::MutexGuard<'static, Option<Device>>, ttStatus> {
    DEVICE.lock().map_err(|_| ttStatus::TT_ERROR_DEVICE_LOCK)
}

/// The architecture of the open device. Compilation is architecture-specific
/// and refuses without one, as a module load needs a context.
pub(crate) fn architecture() -> Result<crate::device::Architecture, ttStatus> {
    let device = lock()?;
    device.as_ref().map(|device| device.arch()).ok_or(ttStatus::TT_ERROR_NO_DEVICE)
}

fn with_device<T>(f: impl FnOnce(&mut Device) -> Result<T, ttStatus>) -> Result<T, ttStatus> {
    let mut device = lock()?;
    let device = device.as_mut().ok_or(ttStatus::TT_ERROR_NO_DEVICE)?;
    f(device)
}

/// The open device's enabled DRAM channel indices, in logical order.
///
/// Empty when no device is open: a caller that needs the count to realise a
/// device layout has no count to use yet, and must not substitute an
/// architecture maximum.
pub fn dram_channels() -> Vec<u8> {
    // Debug aid: force the channel count lowering realizes layouts with, to
    // reproduce a fused part's compile host-side (`SKAM_FORCE_BANKS=7`).
    if let Ok(n) = std::env::var("SKAM_FORCE_BANKS") {
        if let Ok(n) = n.parse::<u8>() {
            return (0..n).collect();
        }
    }
    with_device(|d| Ok(d.dram_channels())).unwrap_or_default()
}
