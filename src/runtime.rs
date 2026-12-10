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

/// Is the debug output enabled (`SKAM_DEBUG`)? Read once: the launch path must
/// not scan the environment per launch.
pub fn debug_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SKAM_DEBUG").is_some())
}

/// Has the on-card dispatcher been turned off (`SKAM_NO_DISPATCH`), keeping
/// every launch on the host path? Read once, as [`debug_enabled`].
fn dispatch_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("SKAM_NO_DISPATCH").is_some())
}

/// Is per-phase launch timing on (`SKAM_LAUNCH_TIMING`)? Read once: the launch
/// path must not scan the environment per launch, and every phase below is a
/// branch on this before it takes a clock reading.
pub fn launch_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SKAM_LAUNCH_TIMING").is_some())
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
        Self {
            last: on.then(std::time::Instant::now),
            phases: Vec::new(),
            tiles: tiles.max(1),
        }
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
        let mut line = format!(
            "launch timing {label}: {} tiles, {:.3} us total",
            self.tiles,
            total.as_secs_f64() * 1.0e6
        );
        for (name, phase) in &self.phases {
            let us = phase.as_secs_f64() * 1.0e6;
            line.push_str(&format!(
                ", {name} {us:.3} us ({:.3} us/tile)",
                us / f64::from(self.tiles)
            ));
        }
        eprintln!("{line}");
    }
}

/// First byte of the kernel config block
/// (`tt_isa::arch::blackhole::l1::KERNEL_CONFIG`), where the device-wide ring
/// sits; the dense program staging follows the ring and the fan-out lists.
const PROGRAM_AREA: u32 = crate::device::PROGRAM_AREA as u32;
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
/// laid out in the data arena ([`crate::alloc::plan_cbs`], `0x2_0000` up to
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
fn quasar_stub(args: u32) -> Vec<u32> {
    use crate::riscv::reg;
    let base = QUASAR_IMAGE_BASE >> 12;
    let mut words = Vec::with_capacity(6);
    words.push(crate::riscv::csrr(reg::T0, crate::riscv::MHARTID));
    words.push(crate::riscv::slli(
        reg::T0,
        reg::T0,
        QUASAR_IMAGE_STRIDE.trailing_zeros(),
    ));
    words.push(crate::riscv::lui(reg::T1, base));
    words.push(crate::riscv::add(reg::T0, reg::T0, reg::T1));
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
fn quasar_finish(mut words: Vec<u32>, ack: bool) -> Vec<u32> {
    use crate::riscv::reg;
    if words.last() == Some(&crate::riscv::ret()) {
        words.pop();
    }
    if ack {
        words.extend(quasar_ack());
    } else {
        words.push(crate::riscv::jal(reg::ZERO, 0));
    }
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
fn quasar_launch(
    device: &mut Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
) -> Result<(), ttStatus> {
    let Some(program) = module.quasar() else {
        eprintln!(
            "libskamandros: this module was compiled for Blackhole, so a Quasar launch has no program to run; compile it with a Quasar device open"
        );
        return Err(ttStatus::TT_ERROR_UNSUPPORTED);
    };
    if program.reader.is_empty() && program.writer.is_empty() {
        eprintln!(
            "libskamandros: this Quasar program has no reader and no writer, so a launch has no movers to run"
        );
        return Err(ttStatus::TT_ERROR_EMPTY_MODULE);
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
    // Stage and start every tile before waiting for any of them: a tile's harts
    // are its own, and the grid is meant to run at once.
    let mut started: Vec<(NocCoord, u32)> = Vec::with_capacity(tiles.len());
    for ((x, y), tile) in &tiles {
        device.select(*tile);
        // This core's logical coordinate: `%x = grid.x` and `%y = grid.y` read
        // it, the same host-written `core_info` Blackhole's dispatch stages.
        device.forget_staged(u64::from(crate::mir::QUASAR_CORE_INFO), 8);
        device.stage_words(u64::from(crate::mir::QUASAR_CORE_INFO), &[*x, *y])?;
        let args = args_for(device, module, params, grid, *tile)?[0].1.clone();
        device.stage_words(u64::from(args_reader(module)), &args)?;
        // The last launch's harts advanced this table's counters and set the
        // ready flag, so the cached words for those ranges are not what is in L1
        // any more.
        device.forget_staged(u64::from(module.iface), 4 * module.iface_words.len() as u64);
        device.forget_staged(u64::from(QUASAR_READY_AT), 4);
        if !module.iface_words.is_empty() {
            device.stage_words(u64::from(module.iface), &module.iface_words)?;
        }
        device.stage_words(u64::from(QUASAR_STUB), &quasar_stub(args_reader(module)))?;
        device.stage_words(u64::from(QUASAR_READY_AT), &[0])?;
        // The mover that reports: the writer drains what the reader pushed, so
        // it finishes last; with no writer the reader is the whole launch.
        let mut harts: Vec<(u8, u32)> = Vec::new();
        if !program.reader.is_empty() {
            harts.push((QUASAR_READER_HART, quasar_image(QUASAR_READER_HART)));
        }
        if !program.writer.is_empty() {
            harts.push((QUASAR_WRITER_HART, quasar_image(QUASAR_WRITER_HART)));
        }
        for (hart, at) in &harts {
            let words = match *hart {
                h if h == QUASAR_READER_HART => &program.reader,
                _ => &program.writer,
            };
            let ack = harts.last().map(|(h, _)| *h) == Some(*hart);
            let image = quasar_finish(words.clone(), ack);
            if 4 * image.len() as u32 > QUASAR_IMAGE_STRIDE {
                eprintln!(
                    "libskamandros: a mover's image is {} words; a Quasar image slot holds {} words",
                    image.len(),
                    QUASAR_IMAGE_STRIDE / 4
                );
                return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
            }
            device.stage_words(u64::from(*at), &image)?;
        }
        // The three compute harts, each in its own firmware slot, held in reset
        // until its image is staged (`MEM_TRISC0_FIRMWARE_BASE` and the 5 KiB
        // stride, `dev_mem_map.h:114-117`).
        let mut triscs: Vec<(Core, u32)> = Vec::new();
        for (trisc, words) in [
            (QUASAR_UNPACK_TRISC, &program.unpack),
            (QUASAR_MATH_TRISC, &program.math),
            (QUASAR_PACK_TRISC, &program.pack),
        ] {
            if words.is_empty() {
                continue;
            }
            let core = Core::Math { engine: 0, trisc };
            let at = QUASAR_COMPUTE_BASE + QUASAR_TRISC_IMAGE_STRIDE * u32::from(trisc);
            let image = quasar_compute_image(words, args_reader(module));
            if 4 * image.len() as u32 > QUASAR_TRISC_IMAGE_STRIDE {
                eprintln!(
                    "libskamandros: TRISC{trisc}'s image is {} words; a Quasar TRISC image slot holds {} words",
                    image.len(),
                    QUASAR_TRISC_IMAGE_STRIDE / 4
                );
                return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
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
    for (tile, generation) in started {
        device.select(tile);
        let done = device.quasar_await(generation);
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
fn quasar_compute_image(words: &[u32], args: u32) -> Vec<u32> {
    use crate::riscv::reg;
    let high = args.wrapping_add(0x800) >> 12;
    let low = args as i32 - ((high as i32) << 12);
    let mut image = Vec::with_capacity(words.len() + 4);
    image.push(crate::riscv::lui(reg::A0, high));
    image.push(crate::riscv::addi(reg::A0, reg::A0, low));
    image.extend_from_slice(words);
    if image.last() == Some(&crate::riscv::ret()) {
        image.pop();
    }
    image.push(crate::riscv::jal(reg::ZERO, 0));
    image
}

/// The device-wide ring's bytes for an argument width: eight slots, aligned so
/// the dense program staging area starts on a 64-byte boundary.
fn ring_bytes_for(args_words: u32) -> u32 {
    crate::device::ring_bytes(args_words)
}

/// Slot `slot`'s reader array in the device-wide ring.
fn ring_slot_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring.base + slot * ring.stride
}

/// The byte offset of a slot's launch record: the record is the reader array,
/// the writer array, then the two tag words and the generation word, so a
/// launch writes all of it as one burst.
fn ring_record_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring_slot_at(ring, slot)
}

/// Bytes of one slot's launch record, before its 32-byte rounding.
fn ring_record_bytes(words: u32) -> u32 {
    2 * writer_offset(words) + 12
}

/// A ring slot's generation word: the record's last word, after the tag. The
/// record's offsets follow the module whose slot this is, not the width the
/// ring was placed at: a module's record is its own two arrays and its tag. A
/// ring installed by another module is read at that module's width (see
/// `Ring::record_words`) while its queued slots drain.
fn ring_generation_at(ring: crate::device::Ring, slot: u32, words: u32) -> u32 {
    ring_record_at(ring, slot) + 2 * writer_offset(words) + 8
}

/// A ring slot's done word, the last word of the slot.
fn ring_done_at(ring: crate::device::Ring, slot: u32) -> u32 {
    ring_slot_at(ring, slot) + ring.stride - 4
}

/// A ring slot's module tag: the record's DRAM endpoint, the first word after
/// the two argument arrays.
fn ring_tag_hi_at(ring: crate::device::Ring, slot: u32, words: u32) -> u32 {
    ring_record_at(ring, slot) + 2 * writer_offset(words)
}

/// A ring slot's module tag: the record's channel offset, the second word
/// after the arrays.
fn ring_tag_lo_at(ring: crate::device::Ring, slot: u32, words: u32) -> u32 {
    ring_tag_hi_at(ring, slot, words) + 4
}

/// The writer's array, as a byte offset from a slot's reader array.
fn writer_offset(args_words: u32) -> u32 {
    crate::device::slot_writer_offset(args_words)
}

/// What a cached launch does not restage: the descriptor's module-dependent
/// fields and the L1 tables the install wrote beside them. Two modules with the
/// same value can share an installed ring (their difference is the slot's tag,
/// which reloads the programs); a different value needs a full installation,
/// because the interface table, the CB plan and the setup program are resident
/// per install and are not part of a launch.
fn descriptor_id(module: &Module, cores: &[Vec<u32>]) -> u64 {
    const FNV: u64 = 0x1000_0000_01b3;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| h = (h ^ v).wrapping_mul(FNV);
    mix(u64::from(module.args_words));
    mix(u64::from(writer_offset(module.args_words)));
    mix(u64::from(module.iface));
    mix(module.iface_words.len() as u64);
    mix(u64::from(iface_pristine(module)));
    mix(1 + u64::from(!module.blackhole().writer.is_empty()));
    // The role mailboxes name the program slots, so the slot plan is part of
    // what a cached launch does not restage: the six program lengths in pack
    // order, and the roles' presence.
    let mut mix_role = |words: &[u32]| {
        mix(words.len() as u64);
        mix(u64::from(!words.is_empty()));
    };
    mix_role(&module.blackhole().reader);
    mix_role(&module.blackhole().writer);
    mix_role(&module.blackhole().setup);
    for words in cores {
        mix_role(words);
    }
    for cb in &module.cbs {
        mix(u64::from(cb.base));
        mix(u64::from(cb.page_bytes));
        mix(u64::from(cb.iface_entry));
    }
    h
}

/// The Quasar path has no dispatcher ring: its argument arrays sit in the
/// kernel config block's staging area.
fn args_writer(module: &Module) -> u32 {
    module.program_area + crate::device::ARGS_BLOCK
}
fn args_reader(module: &Module) -> u32 {
    module.program_area
}

/// The host-started path's two argument arrays: above the dense programs and
/// below the data arena, the room `program_block_bytes` reserves for them.
fn non_ring_reader(module: &Module) -> u32 {
    module.program_end - 2 * crate::device::ARGS_BLOCK
}
fn non_ring_writer(module: &Module) -> u32 {
    non_ring_reader(module) + crate::device::ARGS_BLOCK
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
const BARRIER_SET: u32 = 0xAA;
const BARRIER_RESET: u32 = 0xBB;

/// How many times the barrier word is read before the channel is declared not
/// to answer. A flush is one or two PCIe round trips; a thousand reads is far
/// past that and still bounded, so a channel that is not answering is reported
/// rather than spun on.
const BARRIER_POLLS: u32 = 1000;

/// Slot 0 and 1: RISCV B's reader and writer. 3..6: T0/T1/T2.
const SLOT_READER: u32 = 0;
const SLOT_WRITER: u32 = 1;
/// The setup program's slot. It is not one of the role slots: T0 runs both, and
/// sharing a slot would evict the role program every launch.
const SLOT_SETUP: u32 = 2;
const ROLE_SLOT: [u32; 3] = [3, 4, 5];
/// The fan-out list, which `launch_steps` stages: one packed endpoint per word
/// (`endpoint_of`), `GROUPS_STRIDE` bytes apart.
///
/// One list holds every worker of the part's largest grid: the unified
/// single-level fan-out from the root, 119 workers on Blackhole's 12x10, is
/// 476 bytes, so the stride is 512. The old two-level tree never needed more
/// than a column (40 bytes); the 8 KiB list region still has room this does not
/// use.
const GROUPS_STRIDE: u32 = 0x200;

// The dispatcher's descriptor, in RISCV B's dump block -- which that core's
// executor never writes, because it has no `Dst` to dump. `firmware/src/
// dispatch.rs` holds the same field numbers and the regions of the block; the
// two must be changed together.
/// L1 address of this tile's fan-out list ([`groups_at`]).
const DESC_WORKERS: u32 = 0;
/// Words in this tile's fan-out list.
const DESC_COUNT: u32 = 1;
/// Words in each argument block.
const DESC_ARGS_WORDS: u32 = 2;
/// The writer's block, as a byte offset from [`args_reader`].
const DESC_WRITER_OFFSET: u32 = 3;
/// Words in the CB interface template.
const DESC_IFACE_WORDS: u32 = 4;
/// The semaphore setup program's address; zero for none.
const DESC_SETUP_ADDR: u32 = 5;
/// Words in the setup program.
const DESC_SETUP_WORDS: u32 = 6;
/// This tile's packed endpoint.
const DESC_SELF: u32 = 7;
/// The dispatcher's packed endpoint; zero on the dispatcher itself.
const DESC_DISPATCHER: u32 = 8;
/// How many argument blocks the module has: the reader's, plus the writer's
/// when it has one.
const DESC_BLOCKS: u32 = 9;
/// L1 address of the pristine CB interface table the firmware installs this
/// tile's live table from ([`iface_pristine`]). The dump block cannot hold a
/// table of up to 32 CBs, so the message names it instead of carrying it.
const DESC_IFACE_ADDR: u32 = 10;
/// L1 address of the command ring's slot 0, zero when this module's launches do
/// not use the ring (a depth of one).
const DESC_RING_BASE: u32 = 11;
/// Slots in the ring.
const DESC_RING_DEPTH: u32 = 12;
/// Bytes per slot.
const DESC_RING_STRIDE: u32 = 13;
/// The writer's array, as a byte offset from a slot's reader array.
const DESC_RING_WRITER_OFFSET: u32 = 14;
/// L1 address of this grid's fan-out multicast rectangles (the workers as
/// maximal rectangles, `[x_start, y_start, x_end, y_end]` word-packed), the
/// same partition the executor images use. The list's first word is its
/// rectangle count. Zero when the launch is not dispatchable (the host starts
/// every tile).
const DESC_FAN_RECTS: u32 = 15;
/// The module's DRAM record id, what the dispatcher compares with the one it
/// last loaded (`firmware/src/dispatch.rs`, `MODULE_ID`). Zero never loads.
const DESC_MODULE_ID: u32 = 17;
/// The record's DRAM endpoint, packed as `Endpoint::hi` (`x | y << 6`).
const DESC_RECORD_HI: u32 = 18;
/// The record's offset inside that DRAM channel.
const DESC_RECORD_LO: u32 = 19;
/// The module id the dispatcher last moved into L1; zero before the first
/// load. The host zeroes it when it installs a module afresh.
const DESC_RESIDENT: u32 = 20;
/// Where the dispatcher stages this module's programs, after the device-wide
/// ring. The record's program offsets are relative to it.
const DESC_PROGRAM_BASE: u32 = 21;
/// The record endpoint/offset the dispatcher last loaded, so a slot's tag can
/// be compared with the resident module.
const DESC_RESIDENT_HI: u32 = 22;
const DESC_RESIDENT_LO: u32 = 23;
/// The host's write pointer: the number of slots it has filled. The consumer
/// takes a slot only when this is ahead of its read pointer, so a launch record
/// still in flight is waited for.
const DESC_RING_WPTR: u32 = 253;
/// B's read pointer: the number of slots it has consumed. B owns this word.
const DESC_RING_RPTR: u32 = 254;
/// Words staged by the host at installation. B's read pointer is the last word
/// of its dump block, after the refused read's record; the region between the
/// descriptor's 24 words and the completion word is the fan-out's scratch and
/// is staged as zero.
const DESC_FIELDS: u32 = 255;
/// Words an argument block may hold for the dispatcher path: the fan-out's
/// scratch region in B's dump block (`firmware/src/dispatch.rs`,
/// `SCRATCH_AT`..`DONE_AT`). Must equal `device::RING_MAX_ARGS_WORDS` and the
/// firmware's `SCRATCH_CAPACITY`: the first decides the compiled block's ring
/// layout, this one the launch's path, and the firmware's bound the copy.
const DESC_SCRATCH_CAPACITY: u32 = crate::device::RING_MAX_ARGS_WORDS;

/// The live CB interface table's bytes ([`crate::riscv::cb`]).
const IFACE_TABLE_BYTES: u32 = crate::riscv::cb::COUNT * crate::riscv::cb::STRIDE;

/// The pristine CB interface table: the copy the allocator reserves immediately
/// after the live one (`src/alloc.rs`, `plan_cbs`), so a launch installs the
/// table from L1 instead of through B's dump block.
/// The CB interface table's pristine copy, immediately after the live one.
pub(crate) fn iface_pristine(module: &Module) -> u32 {
    module.iface + IFACE_TABLE_BYTES
}

/// Word `k` of RISCV B's descriptor, in its mailbox's dump block.
fn descriptor_at(k: u32) -> u64 {
    mailbox::launch::Mailbox::b().dump_offset(k / 16, k % 16)
}

/// A tile's NoC endpoint, packed into one word: the coordinate a NoC request
/// names, not the logical grid coordinate a module sees.
fn endpoint_of(tile: NocCoord) -> u32 {
    u32::from(tile.x()) | (u32::from(tile.y()) << 8)
}

/// This launch's program slots, packed from the bottom of the program cache.
///
/// The address goes through the role's launch message, so a slot need not be
/// fixed or of a fixed size: each program gets the room it actually needs, and
/// the five together may use the whole cache below the arguments. tt-metal has
/// no per-role slot either — a kernel binary is bounded by the L1 program
/// region (`MEM_MAX_KERNEL_SIZE` is 1497 KiB on Blackhole,
/// `dev_mem_map.h:79-80`) and shares L1 with the CBs at run time — so a fixed
/// 32 KiB slot would be a limit of this driver, not of the hardware.
struct Slots;

impl Slots {
    /// The six programs' offsets from the staging base, in the order (reader,
    /// writer, setup, T0, T1, T2), each at the next 16-byte boundary.
    fn offsets(module: &Module, cores: &[Vec<u32>; 3]) -> Result<[u32; 6], ttStatus> {
        let sizes = [
            module.blackhole().reader.len(),
            module.blackhole().writer.len(),
            module.blackhole().setup.len(),
            cores[0].len(),
            cores[1].len(),
            cores[2].len(),
        ];
        let mut at = [0u32; 6];
        let mut next = 0u32;
        for (slot, words) in at.iter_mut().zip(sizes) {
            *slot = next;
            let bytes = u32::try_from(words)
                .ok()
                .and_then(|n| n.checked_mul(4))
                .ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
            next = next
                .checked_add(bytes)
                .map(|end| end.div_ceil(16) * 16)
                .ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
        }
        Ok(at)
    }
}

/// The six programs' offsets from the staging base, for the DRAM record
/// (`crate::program_cache`): the dispatcher adds the staging base the descriptor
/// names, so the record does not depend on where this launch stages them.
pub(crate) fn program_l1_offsets(
    module: &Module,
    cores: &[Vec<u32>; 3],
) -> Result<[u32; 6], ttStatus> {
    Slots::offsets(module, cores)
}

/// The six programs' L1 slots at `base`, refusing a launch whose programs would
/// run into the fan-out lists.
pub(crate) fn program_slots_at(
    module: &Module,
    cores: &[Vec<u32>; 3],
    base: u32,
) -> Result<[u32; 6], ttStatus> {
    let offsets = Slots::offsets(module, cores)?;
    let end = module.program_end;
    let mut slots = [0u32; 6];
    for (slot, offset) in slots.iter_mut().zip(offsets) {
        *slot = base
            .checked_add(offset)
            .ok_or(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE)?;
        if *slot > end {
            let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
            eprintln!(
                "libskamandros: {status}: a program slot at {slot:#x} passes the data arena at {end:#x}"
            );
            return Err(status);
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
    with_device(|d| d.alloc(bytes, page))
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
        eprintln!(
            "libskamandros: the launch passed {} parameters; the module declares {}",
            params.len(),
            module.params.len()
        );
        return Err(ttStatus::TT_ERROR_ARGUMENT);
    }
    let grid = resolve_grid(module, params)?;
    if module.blackhole().reader.is_empty()
        && module.blackhole().writer.is_empty()
        && module.blackhole().cores.iter().all(Vec::is_empty)
    {
        eprintln!(
            "libskamandros: the module has no reader, no writer and no compute program, so there is nothing to launch"
        );
        return Err(ttStatus::TT_ERROR_UNSUPPORTED);
    }
    with_device(|device| {
        let started = launch_timing_enabled().then(std::time::Instant::now);
        let pending = begin(device, module, params, grid)?;
        let submitted = started.map(|at| at.elapsed());
        pending.await_all(device)?;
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
#[derive(Clone, Debug)]
enum Cell {
    /// The mailbox `ACK` of a tile the host started itself.
    Ack { tile: NocCoord, generation: u32 },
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

/// A launch that has been started and not yet acknowledged: the generation each
/// started cell must report, and nothing else. [`Pending::await_all`] waits for
/// them; [`crate::queue`] hands the same value to an event, which is what makes
/// an OpenCL-shaped queue possible without moving the staging.
#[derive(Clone, Debug)]
pub struct Pending {
    cells: Vec<Cell>,
    /// Shared by every clone: a launch can be waited for twice — the queue's
    /// event and the check-6 write-conflict wait clone the same value — and a
    /// ring slot's done word can be overwritten by a later lap before the
    /// second waiter runs. The first successful wait records completion here,
    /// so the second is idempotent without reading a reused word.
    complete: Arc<AtomicBool>,
}

impl Pending {
    fn new(cells: Vec<Cell>) -> Self {
        Self {
            cells,
            complete: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A pending with nothing behind it: a user event.
    #[must_use]
    pub fn empty() -> Self {
        let pending = Self::new(Vec::new());
        pending.complete.store(true, Ordering::Relaxed);
        pending
    }

    /// A launch the host started on `tiles`, each of which acks its own mailbox.
    fn acks(cells: Vec<(NocCoord, u32)>) -> Self {
        Self::new(
            cells
                .into_iter()
                .map(|(tile, generation)| Cell::Ack { tile, generation })
                .collect(),
        )
    }

    /// A launch the dispatcher consumed from ring `slot`: its done word is where
    /// the host hears about it.
    fn slot(tile: NocCoord, at: u32, generation: u32, slot_after: u32, slot: u32) -> Self {
        Self::new(vec![Cell::Done {
            tile,
            at,
            generation,
            slot,
            slot_after,
        }])
    }

    /// The `(tile, generation)` each cell reports.
    pub fn cells(&self) -> impl Iterator<Item = (NocCoord, u32)> + '_ {
        self.cells.iter().map(|cell| match *cell {
            Cell::Ack { tile, generation }
            | Cell::Done {
                tile, generation, ..
            } => (tile, generation),
        })
    }

    /// Whether every started cell has reported, without waiting.
    pub fn is_complete(&self, device: &mut Device) -> Result<bool, ttStatus> {
        if self.complete.load(Ordering::Relaxed) {
            return Ok(true);
        }
        for cell in &self.cells {
            match *cell {
                Cell::Ack { tile, generation } => {
                    device.select(tile);
                    let mb = mailbox::launch::Mailbox::b();
                    if device.read32_poll(mb.ack())? != generation {
                        return Ok(false);
                    }
                }
                Cell::Done {
                    tile,
                    at,
                    generation,
                    ..
                } => {
                    device.select(tile);
                    if device.read32_poll(u64::from(at))? != generation {
                        return Ok(false);
                    }
                }
            }
        }
        self.complete.store(true, Ordering::Relaxed);
        Ok(true)
    }

    /// Wait for every started cell, reporting the first panic or timeout.
    /// Idempotent: neither `ACK` nor a done word is cleared by its launch, and a
    /// completion already recorded here survives a ring slot's reuse.
    pub fn await_all(&self, device: &mut Device) -> Result<(), ttStatus> {
        if self.complete.load(Ordering::Relaxed) {
            return Ok(());
        }
        for cell in &self.cells {
            match *cell {
                Cell::Ack { tile, generation } => {
                    device.select(tile);
                    let mb = mailbox::launch::Mailbox::b();
                    if debug_enabled() {
                        eprintln!(
                            "[launch] await: tile ({}, {}) ACK {:#x} == generation {generation}",
                            tile.x(),
                            tile.y(),
                            mb.ack(),
                        );
                    }
                    device.await_launch(mb, generation)?;
                }
                Cell::Done {
                    tile,
                    at,
                    generation,
                    slot,
                    slot_after,
                } => {
                    device.select(tile);
                    let mb = mailbox::launch::Mailbox::b();
                    if debug_enabled() {
                        eprintln!(
                            "[launch] await: tile ({}, {}) done word {at:#x} == generation {generation}",
                            tile.x(),
                            tile.y(),
                        );
                        debug_niu(device, "before");
                    }
                    device.await_done(mb, at, generation, Some(slot_after))?;
                    device.note_slot_acked(slot, generation);
                    if debug_enabled() {
                        debug_niu(device, "after");
                    }
                }
            }
            if debug_enabled() {
                eprintln!("[launch] await: cell complete");
            }
        }
        self.complete.store(true, Ordering::Relaxed);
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
    let reqs = niu::reqs_outstanding(crate::mover::TXN);
    let outgoing = 0x0200 + (32 + crate::mover::TXN.index() as u64) * 4;
    for (name, base) in [("Noc0", niu::NOC0_BASE), ("Noc1", niu::NOC1_BASE)] {
        let acked = device
            .read32(base + niu::WR_ACK_RECEIVED)
            .unwrap_or(0xdead_beef);
        let rd = device
            .read32(base + niu::RD_RESP_RECEIVED)
            .unwrap_or(0xdead_beef);
        let out = device.read32(base + reqs).unwrap_or(0xdead_beef);
        let going = device.read32(base + outgoing).unwrap_or(0xdead_beef);
        eprintln!(
            "[launch] niu {when}: {name} wr_ack {acked} rd_resp {rd} reqs_outstanding({}) {} outgoing {}",
            crate::mover::TXN.index(),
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
    with_device(|device| begin(device, module, params, grid))
}

/// Wait for a started launch from outside the device lock.
pub fn await_pending(pending: &Pending) -> Result<(), ttStatus> {
    with_device(|device| pending.await_all(device))
}

/// Whether a started launch has been acknowledged, from outside the device
/// lock.
pub fn pending_complete(pending: &Pending) -> Result<bool, ttStatus> {
    with_device(|device| pending.is_complete(device))
}

/// Start `module` without waiting for it: the staging and the generation are
/// [`launch`]'s, and the returned [`Pending`] is its second half.
pub fn begin(
    device: &mut Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
) -> Result<Pending, ttStatus> {
    // A device a timeout left stranded refuses before any card access; the
    // latch's only clear is a reopen (`runtime::init`).
    device.refuse_if_wedged()?;
    // The launch argument's capacity was checked against the parameter's
    // declaration by the ABI's entry (`runtime::check_param_capacity`), before
    // anything was touched, so its refusal carries the reason.
    // The addresses this launch writes, from the compiler's body-derived set.
    // A launch that would write one an unfinished launch wrote waits for that
    // launch first: two launches racing one answer buffer are invisible to a
    // per-launch check (`wait_for_written_buffers`).
    let mark = launch_timing_enabled().then(std::time::Instant::now);
    let written = written_addresses(module, params);
    let listed = mark.map(|at| at.elapsed());
    device.wait_for_written_buffers(&written, module.hash)?;
    if let (Some(started), Some(listed)) = (mark, listed) {
        eprintln!(
            "launch timing write check: written addresses {:.3} us, conflict scan {:.3} us",
            listed.as_secs_f64() * 1.0e6,
            (started.elapsed() - listed).as_secs_f64() * 1.0e6
        );
    }
    let before = device.host_l1_bytes();
    match run_begin(device, module, params, grid) {
        Ok(pending) => {
            if debug_enabled() {
                let after = device.host_l1_bytes();
                eprintln!(
                    "launch: host L1 bytes {} -> {} (this launch staged {}), host DRAM bytes {}",
                    before,
                    after,
                    after - before,
                    device.host_dram_bytes(),
                );
            }
            device.note_written_buffers(written, pending.clone(), module.hash);
            Ok(pending)
        }
        Err(status) => Err(status),
    }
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
/// The caller (the ABI's launch entry) runs this before it touches any state,
/// so the refusal carries its reason; a handle that is not a live allocation
/// is left to `args_for`'s own refusal, which names that one cause.
pub fn check_param_capacity(module: &Module, params: &[u64]) -> Result<(), String> {
    // No open device means no launch: the launch path reports that by itself.
    let Ok(refusals) = with_device(|device| Ok(capacity_scan(device, module, params))) else {
        return Ok(());
    };
    let Some(first) = refusals.first().cloned() else {
        return Ok(());
    };
    eprintln!("libskamandros: {}: {first}", ttStatus::TT_ERROR_ARGUMENT);
    Err(first)
}

/// The scan behind [`check_param_capacity`]: every argument that cannot hold
/// its declared parameter, as the refusal's message.
fn capacity_scan(device: &Device, module: &Module, params: &[u64]) -> Vec<String> {
    let mut refusals = Vec::new();
    for (index, kind) in module.params.iter().enumerate() {
        let (crate::compile::ParamKind::Tensor { .. }
        | crate::compile::ParamKind::TensorMut { .. }) = *kind
        else {
            continue;
        };
        let Some(&declared) = module.param_bytes.get(index) else {
            refusals.push(format!(
                "parameter {index} is a tensor, but the module carries no declared size for it ({} sizes for {} parameters)",
                module.param_bytes.len(),
                module.params.len()
            ));
            continue;
        };
        let Some(live) = device.interleaved_at(params[index]) else {
            continue;
        };
        if let Some(message) = capacity_error(index, declared, live.bytes as u64, live.page) {
            refusals.push(message);
        }
    }
    refusals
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

#[cfg(test)]
mod tests {
    use super::capacity_error;

    /// A launch argument shorter than the parameter it binds is the wedge the
    /// card took: the body walked pages past the caller's allocation and the
    /// NoC write was never acknowledged. It must be a refusal that names the
    /// parameter and both sizes, and an argument that holds the declaration
    /// (or more than it) must still launch.
    ///
    /// The allocation counts in whole pages: a logical shape is padded to its
    /// tile layout, so 136 bytes asked of a 4096-byte page holds that page.
    #[test]
    fn a_short_parameter_argument_refuses() {
        let declared = 768 * 4096; // the scan's `%po = param f32 786432`
        assert!(
            capacity_error(9, declared, declared, 4096).is_none(),
            "an argument that holds the declaration launches"
        );
        assert!(
            capacity_error(9, declared, declared + 4096, 4096).is_none(),
            "a larger allocation that holds the parameter launches"
        );
        assert!(
            capacity_error(9, 4096, 136, 4096).is_none(),
            "a one-page declaration is held by a one-page allocation however small its logical shape"
        );
        assert!(
            capacity_error(9, 2 * 4096, 4096 + 8, 4096).is_none(),
            "two declared pages are held by two allocated pages"
        );
        let refusal = capacity_error(9, declared, 4096, 4096)
            .expect("a one-page argument for a 768-page parameter refuses");
        assert!(
            refusal.contains("parameter 9"),
            "the refusal names the parameter: {refusal}"
        );
        assert!(
            refusal.contains(&format!("declares {declared} bytes")),
            "the refusal names the declaration: {refusal}"
        );
        assert!(
            refusal.contains("holds 4096 bytes"),
            "the refusal names the argument: {refusal}"
        );
        assert!(
            refusal.contains("768 of its 4096 byte pages"),
            "the refusal names the pages: {refusal}"
        );
    }
}

/// The DRAM addresses of the parameters the compiler says this launch writes,
/// in parameter order. Scalars are never in [`Module::written`]; the ordinals
/// come from [`crate::compile::written_params`] over the same parameter list.
fn written_addresses(module: &Module, params: &[u64]) -> Vec<u64> {
    let mut addresses = Vec::with_capacity(module.written.len());
    for &ordinal in &module.written {
        let index = ordinal as usize;
        match module.params.get(index) {
            Some(crate::compile::ParamKind::Tensor { .. })
            | Some(crate::compile::ParamKind::TensorMut { .. }) => {
                addresses.push(
                    *params
                        .get(index)
                        .expect("a written parameter has a launch argument"),
                );
            }
            Some(crate::compile::ParamKind::Scalar) => {
                unreachable!("written_params only returns tensor parameters")
            }
            None => unreachable!("written_params only returns declared parameters"),
        }
    }
    addresses
}

fn run(
    device: &mut Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
) -> Result<(), ttStatus> {
    // The two chips launch differently and neither path can stand in for the
    // other: Blackhole runs its own firmware on five cores, Quasar has no such
    // firmware and runs the two movers the module carries for it.
    if device.arch() == crate::device::Architecture::Quasar {
        let result = quasar_launch(device, module, params, grid);
        if result.is_err() {
            device.quasar_quiesce()?;
        }
        return result;
    }
    let result =
        run_begin(device, module, params, grid).and_then(|pending| pending.await_all(device));
    if result.is_err() {
        // A failed launch is a status, not a wedged tile: stop the cores this
        // launch started and clear the mailboxes it wrote before returning, so
        // the next launch starts from a known state. No `ttReset` exists; this
        // is the driver's own cleanup.
        device.quiesce()?;
    }
    result
}

/// The grid extent of one axis, from the launch's scalar arguments. Zero, a
/// value beyond the part and a malformed expression are refused.
fn resolve_grid(module: &Module, params: &[u64]) -> Result<[u32; 2], ttStatus> {
    let mut grid = [0u32; 2];
    for (axis, term) in module.grid.iter().enumerate() {
        let value = grid_eval(term, module, params)?;
        grid[axis] = u32::try_from(value)
            .ok()
            .filter(|n| *n > 0)
            .ok_or(ttStatus::TT_ERROR_GRID)?;
    }
    Ok(grid)
}

fn grid_eval(
    term: &crate::compile::GridTerm,
    module: &Module,
    params: &[u64],
) -> Result<i64, ttStatus> {
    use crate::compile::GridTerm;
    use crate::ir::BOp;
    let value = match term {
        GridTerm::Const(n) => i64::from(*n),
        GridTerm::Param(index) => {
            let index = *index as usize;
            if module.params.get(index) != Some(&crate::compile::ParamKind::Scalar) {
                eprintln!(
                    "libskamandros: a grid term names parameter {index}, which is {:?}; only a scalar parameter can be a grid extent",
                    module.params.get(index)
                );
                return Err(ttStatus::TT_ERROR_GRID);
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
                BOp::Pow => a
                    .checked_pow(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?)
                    .ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::Max => a.max(b),
                BOp::Min => a.min(b),
                BOp::BitAnd => a & b,
                BOp::BitOr => a | b,
                BOp::BitXor => a ^ b,
                BOp::BitShiftLeft => a
                    .checked_shl(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?)
                    .ok_or(ttStatus::TT_ERROR_GRID)?,
                BOp::BitShiftRight => a
                    .checked_shr(u32::try_from(b).map_err(|_| ttStatus::TT_ERROR_GRID)?)
                    .ok_or(ttStatus::TT_ERROR_GRID)?,
                _ => {
                    eprintln!(
                        "libskamandros: grid expression uses {op:?}, which has no grid evaluation"
                    );
                    return Err(ttStatus::TT_ERROR_GRID);
                }
            }
        }
    };
    Ok(value)
}

/// The arguments base of each data mover's array.
fn args_at(module: &Module, niu: Niu) -> u32 {
    if niu == Niu::Noc1 {
        args_writer(module)
    } else {
        args_reader(module)
    }
}

/// Are every tensor parameter's handles live? A cached launch record is only
/// reused while the tensors it names exist; a launch after a free composes and
/// refuses through `args_for` as before. A handle never names a different
/// tensor later (`device::Interleaved`'s tombstone), so this is the one
/// refusal the cache could otherwise skip.
fn tensors_live(device: &Device, module: &Module, params: &[u64]) -> bool {
    module
        .params
        .iter()
        .zip(params)
        .all(|(kind, word)| match *kind {
            crate::compile::ParamKind::Tensor { .. }
            | crate::compile::ParamKind::TensorMut { .. } => device.interleaved_at(*word).is_some(),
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
        args.reserve(
            crate::mover::ARG_HEAD + module.params.len() * crate::mover::INTERLEAVED_WORDS,
        );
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
        let mut endpoints = [0u32; crate::mover::MAX_BANKS];
        for (position, channel) in channels.iter().enumerate() {
            endpoints[position] = device.dram_hi(u64::from(*channel) * channel_bytes, *niu)?;
        }
        args.extend_from_slice(&endpoints);
        args.push(channels.len() as u32);
        args.extend_from_slice(&[
            grid[0],
            grid[1],
            module.iface,
            tile_word,
            module.mcast_base,
            module.coords,
            grid[0],
            grid[1],
        ]);
        for (index, kind) in module.params.iter().enumerate() {
            let word = params[index];
            let (crate::compile::ParamKind::Tensor { .. }
            | crate::compile::ParamKind::TensorMut { .. }) = *kind
            else {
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
                eprintln!(
                    "libskamandros: parameter {index} is tensor address {word:#x}, which is not a live interleaved DRAM allocation (freed handles name nothing)"
                );
                return Err(ttStatus::TT_ERROR_ARGUMENT);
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

fn run_begin(
    device: &mut Device,
    module: &Module,
    params: &[u64],
    grid: [u32; 2],
) -> Result<Pending, ttStatus> {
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
                        eprintln!(
                            "libskamandros: the DRAM barrier word at offset {DRAM_BARRIER:#x} of channel {channel} still reads {:#010x}, not {flag:#010x}: the host's writes are not reaching that channel",
                            u32::from_le_bytes(back)
                        );
                        return Err(ttStatus::TT_ERROR_DEVICE);
                    }
                }
            }
        }
        device.mark_dram_clean();
    }
    timing.add("dram barrier", mark);

    // The logical grid the module asks for, as physical tiles, row-major. Each
    // tile's logical coordinate is what `grid.x`/`grid.y` read.
    let mut tiles = Vec::with_capacity(grid[0] as usize * grid[1] as usize);
    for y in 0..grid[1] {
        for x in 0..grid[0] {
            tiles.push(((x, y), device.tile_at(x, y)?));
        }
    }
    // Which processors the launch starts. Only RISCV B reads it: it starts the
    // reader's and the writer's cores and the three Tensors threads itself.
    let mut enables = 0u32;
    if !module.blackhole().reader.is_empty() {
        enables |= mailbox::launch::ENABLE_B;
    }
    if !module.blackhole().writer.is_empty() {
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
    if crate::runtime::debug_enabled() {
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
            module.blackhole().reader.len(),
            module.blackhole().writer.len(),
            module
                .blackhole()
                .cores
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            module.program_end,
        );
    }
    if 4 * args_words as u64 > u64::from(crate::device::ARGS_BLOCK) {
        eprintln!(
            "libskamandros: one argument block is {args_words} words ({} bytes), more than the {}-byte block",
            4 * args_words,
            crate::device::ARGS_BLOCK
        );
        return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
    }
    // One fan-out list: every non-root tile, started by the root and reporting
    // to it. A single level is the general rule -- a site's descriptor names its
    // own coordinate and the grid's root, and nothing about it depends on the
    // grid -- so the same tile stays configured across a grid change. The cost
    // is one core issuing every worker's block and generation: ~40 us of NoC
    // issues at 120 tiles on card 0, against a launch that runs 1.4-2.3 ms, and
    // it is paid by the dispatcher, not by the host per site.
    //
    // The list is packed NoC endpoints (`endpoint_of`): physical coordinates,
    // which is what a NoC request names, not the logical grid a module sees.
    let mark = timing.started();
    let root = endpoint_of(tiles[0].1);
    // The worker list and fan-out rectangles are a function of the grid alone,
    // so a repeated grid reuses the ones this process built last.
    let cached_plan = device
        .grid_plan(grid)
        .map(|(workers, rects)| (workers.to_vec(), rects.to_vec()));
    let (worker_list, fan_rect_words) = match cached_plan {
        Some(plan) => plan,
        None => {
            let workers: Vec<u32> = tiles
                .iter()
                .skip(1)
                .map(|(_, tile)| endpoint_of(*tile))
                .collect();
            // The same worker set as maximal rectangles, for the fan-out's multicasts:
            // one word per rectangle, `x_end | y_end << 6 | x_start << 12 | y_start << 18`
            // (tt-metal's `NOC_MULTICAST_COORD`). The workers are not a rectangle when
            // the dispatcher is inside the grid's first row (it is excluded here), so a
            // 12x10 grid is two rectangles, not one.
            let fan_workers: Vec<NocCoord> = tiles.iter().skip(1).map(|(_, tile)| *tile).collect();
            let fan_rects = crate::device::worker_rectangles(&fan_workers);
            // One word of count, then one word per rectangle: the descriptor has a
            // single free word (`RING_SLOT` owns 16), so the count lives in the list.
            let mut rects: Vec<u32> = Vec::with_capacity(1 + fan_rects.len());
            rects.push(fan_rects.len() as u32);
            rects.extend(fan_rects.iter().map(|[x0, y0, x1, y1]| {
                u32::from(*x1)
                    | (u32::from(*y1) << 6)
                    | (u32::from(*x0) << 12)
                    | (u32::from(*y0) << 18)
            }));
            if rects.len() as u64 * 4 + u64::from(GROUPS_STRIDE)
                > u64::from(crate::device::GROUPS_BYTES)
            {
                eprintln!(
                    "libskamandros: the {} fan-out rectangles of grid {}x{} need {} bytes after the {GROUPS_STRIDE}-byte list, more than the {}-byte list region",
                    fan_rects.len(),
                    grid[0],
                    grid[1],
                    rects.len() * 4,
                    crate::device::GROUPS_BYTES,
                );
                return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
            }
            device.note_grid_plan(grid, workers.clone(), rects.clone());
            (workers, rects)
        }
    };
    timing.add("grid plan", mark);
    if u64::from(GROUPS_STRIDE) > u64::from(crate::device::GROUPS_BYTES) {
        eprintln!(
            "libskamandros: the fan-out list needs {} bytes, more than the {}-byte list region",
            GROUPS_STRIDE,
            crate::device::GROUPS_BYTES
        );
        return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
    }
    // The tile whose B fans the next launch out from: the grid's first tile,
    // whose B is resident like every other tile's. It costs no tile of the
    // grid, which is the point -- tt-metal's dispatcher takes a whole column,
    // because its dispatch core is a full-time ring processor and cannot also
    // compute.
    let dispatcher = tiles[0].1;
    let fingerprint = module.hash.rotate_left(17) ^ (u64::from(grid[1]) << 32) ^ u64::from(grid[0]);
    let dispatchable = interface.len() as u32 <= IFACE_TABLE_BYTES / 4
        && args_words as u32 <= DESC_SCRATCH_CAPACITY;
    // The device-wide ring is one region at the staging base; a module needs
    // its argument width to fit the installed slots, and a module with a
    // collective or a coordinate table needs the L1 tables staged beside its
    // programs. Those tables are host-written once, outside the DRAM record,
    // so the ring may carry such a module only when it is the module that
    // staged them (`ring.module`); another module over the same ring has no
    // tables of its own. The grid is *not* part of the test: a tile's
    // descriptor names its own coordinate and the root, so the same installed
    // ring carries every grid over tiles that are already configured. A grid
    // that reaches a tile not yet configured stages that tile once, in the
    // loop below.
    let descriptor = descriptor_id(module, cores);
    let compatible = |ring: crate::device::Ring| {
        (args_words as u32) <= ring.args_words
            && ring.descriptor == descriptor
            && ((module.mcast_sites == 0 && module.coords == 0) || ring.module == fingerprint)
    };
    let ring_reuse = dispatchable && !dispatch_disabled() && device.ring().is_some_and(compatible);
    // Only one full installation's ring/descriptor may exist at a time. A
    // different width or grid replaces it once every queued slot has finished:
    // the host waits for the slot's done word (tt-metal's host waits for the
    // launch's go signal before it reuses a launch-message slot), so a module
    // that follows another installation is never refused.
    let ring = if ring_reuse {
        let ring = device
            .ring()
            .expect("ring_reuse requires an installed ring");
        if debug_enabled() {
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
            if debug_enabled() {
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
                let generation = device.read32(u64::from(ring_generation_at(
                    previous,
                    slot,
                    previous.record_words,
                )))?;
                let done = device.read32(u64::from(ring_done_at(previous, slot)))?;
                if debug_enabled() {
                    eprintln!(
                        "[launch] previous slot {slot}/{}: generation_at {:#x} done_at {:#x} generation {generation} done {done}{}",
                        previous.depth,
                        ring_generation_at(previous, slot, previous.record_words),
                        ring_done_at(previous, slot),
                        if generation != 0 && generation != done {
                            " -> awaiting the consumer"
                        } else {
                            ""
                        },
                    );
                }
                if generation != 0 && generation != done {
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
                if let Err(status) =
                    device.await_done(mb, ring_done_at(previous, slot), generation, None)
                {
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
            depth: if dispatchable {
                crate::device::RING_DEPTH
            } else {
                1
            },
            // One stride for every module, so a slot lands where the installed
            // B already looks (`device::RING_SLOT_BYTES`): the ring is a device
            // structure, not a per-module one.
            stride: crate::device::RING_SLOT_BYTES,
            args_words: if dispatchable {
                crate::device::RING_MAX_ARGS_WORDS
            } else {
                args_words as u32
            },
            record_words: args_words as u32,
            descriptor: descriptor_id(module, cores),
            grid,
            module: fingerprint,
        };
        if debug_enabled() {
            eprintln!(
                "[launch] ring install: dispatcher ({}, {}) base {:#x} depth {} stride {} args_words {} grid {}x{} dispatchable {}",
                ring.dispatcher.x(),
                ring.dispatcher.y(),
                ring.base,
                ring.depth,
                ring.stride,
                ring.args_words,
                grid[0],
                grid[1],
                dispatchable,
            );
        }
        ring
    };
    // The ring at the block's base, then the fan-out lists at a device-wide
    // address, then the dense programs. The lists are outside the per-module
    // staging so a cached module switch (a different program size) still finds
    // the descriptor's worker lists where the install put them.
    let mark = timing.started();
    let groups_at = if dispatchable {
        ring.base + ring_bytes_for(ring.args_words)
    } else {
        PROGRAM_AREA
    };
    let program_base = groups_at + crate::device::GROUPS_BYTES;
    let slots = program_slots_at(module, cores, program_base)?;
    timing.add("slot plan", mark);
    // The dense staging area must end before the data arena.
    let packed = crate::device::packed_programs(&[
        module.blackhole().reader.len(),
        module.blackhole().writer.len(),
        module.blackhole().setup.len(),
        cores[0].len(),
        cores[1].len(),
        cores[2].len(),
    ])?;
    let staging_end = program_base + crate::device::STAGE_MIN.max(packed);
    if staging_end > module.program_end {
        let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
        eprintln!(
            "libskamandros: {status}: ring {} bytes at {:#x} plus {} bytes of fan-out lists and {} bytes of dense staging ends at {staging_end:#x}, past the data arena at {:#x}",
            if dispatchable {
                ring_bytes_for(ring.args_words)
            } else {
                0
            },
            ring.base,
            crate::device::GROUPS_BYTES,
            crate::device::STAGE_MIN.max(packed),
            module.program_end,
        );
        return Err(status);
    }
    // A new installation starts its ring at slot 0; a reuse keeps the ring and
    // its descriptors, and only a tile this grid reaches for the first time is
    // configured below.
    if !ring_reuse {
        device.reset_ring();
        // A replacement ring or a non-dispatchable launch stages a different
        // descriptor shape, so no tile is known to hold the unified one.
        device.forget_configured();
    }
    timing.add("stage slots", mark);

    // The five executor images are written once, on the dispatcher tile, and
    // copied from there to every other tile over the NoC before any worker is
    // released (`device::start_executors`). The per-tile staging below writes
    // only the config beside them.
    // A reused ring over a grid whose every tile is already configured has no
    // tile to stage, so the per-tile walk is skipped whole rather than
    // re-checked 120 times.
    let skip_staging = ring_reuse && device.all_configured(&tiles);
    let mark = timing.started();
    #[cfg(feature = "firmware")]
    if device.arch() == crate::device::Architecture::Blackhole && !skip_staging {
        let workers: Vec<NocCoord> = tiles.iter().skip(1).map(|(_, tile)| *tile).collect();
        device.note_executor_images(dispatcher, &workers);
    }
    timing.add("executor images", mark);

    // Every tile is staged. Then the grid is started from one tile, which fans
    // the launch out over the NoC to the rest (`firmware/src/dispatch.rs`);
    // a module too wide for the descriptor's block scratch is started on every
    // tile by the host instead.
    let mut launched: Vec<(NocCoord, u32)> = Vec::new();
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
        // This core's logical coordinate, host-written like tt-metal's
        // `core_info`: `%x = grid.x` and `%y = grid.y` read it.
        device.stage_words(u64::from(crate::mir::CORE_INFO), &[*x, *y])?;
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
        device.write32(descriptor_at(DESC_RING_BASE), 0)?;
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
        let [args, writer_args] = args_for(device, module, params, grid, *tile)?.map(|(_, v)| v);
        // The two arrays of this launch's slot: the device-wide ring when the
        // module is dispatchable, otherwise the host-started block's arrays.
        let slot_zero = ring_slot_at(ring, 0);
        let reader_at = if dispatchable {
            slot_zero
        } else {
            non_ring_reader(module)
        };
        let writer_at = if dispatchable {
            slot_zero + writer_offset(args_words as u32)
        } else {
            non_ring_writer(module)
        };
        // Both arrays before the first core starts, not only as a side effect of
        // a mover run. Staged: a repeat launch writes only the words that differ.
        device.write_words(u64::from(reader_at), &args)?;
        device.write_words(u64::from(writer_at), &writer_args)?;
        let iface = device.read32(u64::from(reader_at) + 8)?;
        device.note_iface(iface);
        timing.add("tile args", mark);
        // The ring's own words before the descriptor that turns the ring on.
        // Nothing is zeroed: a slot's generation word is only read once the
        // host publishes that slot (B's read pointer reaches it only after the
        // write pointer does, and the write pointer is staged to zero here),
        // so a stale generation is never consumed. The generation the host
        // writes into slot 0 is made higher than every done word the
        // dispatcher's ring still holds (`seed_generation` below), so a stale
        // done word can never satisfy the await that follows. Only slot 0's
        // record tag is staged here, before `RING_BASE` makes the ring visible.
        let mark = timing.started();
        if dispatchable {
            device.write_words(
                u64::from(ring_tag_hi_at(ring, 0, args_words as u32)),
                &[record.endpoint, record.offset as u32],
            )?;
            // The descriptor below turns the ring on, and the tag is ordered
            // before it by the fence before `RING_BASE` below: no host poll is
            // needed for B to see the tag first.
        }
        timing.add("tile tag", mark);
        // The descriptor: the tiles this one fans out to, the width of the
        // argument blocks, the setup program, and the address of the pristine
        // CB interface table. It lives in B's dump block, which its executor
        // never writes (`firmware/src/dispatch.rs` has the same field numbers).
        let mark = timing.started();
        // The root is the grid's first tile and fans out to every worker; every
        // other tile fans out to nobody and reports to the root. That shape is
        // the same for every grid, which is what lets a tile stay configured.
        let (list_slot, parent) = if index == 0 {
            (0usize, 0u32)
        } else {
            (usize::MAX, root)
        };
        let list = if index == 0 { Some(&worker_list) } else { None };
        let setup = if compute && !module.blackhole().setup.is_empty() {
            (
                slots[SLOT_SETUP as usize],
                module.blackhole().setup.len() as u32,
            )
        } else {
            (0, 0)
        };
        let mut desc = vec![0u32; DESC_FIELDS as usize];
        desc[DESC_WORKERS as usize] =
            list.map_or(0, |_| groups_at + list_slot as u32 * GROUPS_STRIDE);
        // Zero when the host starts every tile itself: then no tile fans out,
        // and a launch the host has not finished staging is never started.
        desc[DESC_COUNT as usize] = if dispatchable {
            list.map_or(0, |list| list.len() as u32)
        } else {
            0
        };
        desc[DESC_ARGS_WORDS as usize] = args_words as u32;
        desc[DESC_WRITER_OFFSET as usize] = writer_offset(args_words as u32);
        desc[DESC_IFACE_WORDS as usize] = interface.len() as u32;
        desc[DESC_IFACE_ADDR as usize] = iface_pristine(module);
        if dispatchable {
            desc[DESC_RING_DEPTH as usize] = ring.depth;
            desc[DESC_RING_STRIDE as usize] = ring.stride;
            desc[DESC_RING_WRITER_OFFSET as usize] = writer_offset(args_words as u32);
            // A fresh installation starts both pointers at zero: B's read
            // pointer is what tells it the next slot is slot 0.
            desc[DESC_RING_WPTR as usize] = 0;
            desc[DESC_RING_RPTR as usize] = 0;
        }
        desc[DESC_SETUP_ADDR as usize] = setup.0;
        desc[DESC_SETUP_WORDS as usize] = setup.1;
        desc[DESC_BLOCKS as usize] = 1 + u32::from(!module.blackhole().writer.is_empty());
        desc[DESC_FAN_RECTS as usize] = if dispatchable && fan_rect_words[0] > 0 {
            groups_at + GROUPS_STRIDE
        } else {
            0
        };
        desc[DESC_SELF as usize] = endpoint_of(*tile);
        // Zero on the root: it reports to nobody, and a tile that reports
        // increments its parent's completion counter. **Zero on every tile of a
        // host-started launch**: there is no dispatcher and no fan-out, the host
        // wrote each tile's own argument block, and a nonzero value makes the
        // firmware thread the tile as a dispatcher worker -- `patch_args_tile`
        // patches the argument array at the ring writer offset
        // (`slot_writer_offset(args_words)`), while a host-started module's
        // writer array sits a whole `ARGS_BLOCK` above the reader's
        // (`runtime::non_ring_writer`) -- and `report` increments a counter no
        // one awaits.
        desc[DESC_DISPATCHER as usize] = if dispatchable { parent } else { 0 };
        // This module's DRAM record: the id the dispatcher compares and the
        // record's own endpoint and channel offset. The resident tag is zeroed
        // so a fresh installation reloads the programs even if they happen to
        // be the ones already in L1. The staging base is where this module's
        // programs will be loaded from the record.
        desc[DESC_MODULE_ID as usize] = record.id;
        desc[DESC_RECORD_HI as usize] = record.endpoint;
        desc[DESC_RECORD_LO as usize] = record.offset as u32;
        desc[DESC_RESIDENT as usize] = 0;
        desc[DESC_PROGRAM_BASE as usize] = program_base;
        desc[DESC_RESIDENT_HI as usize] = 0;
        desc[DESC_RESIDENT_LO as usize] = 0;
        device.stage_words(descriptor_at(0), &desc)?;
        timing.add("tile descriptor", mark);
        // The ring is enabled by its own store, after the block and the ring's
        // own words are committed. B's idle loop reads `RING_BASE` and only then
        // `RING_DEPTH`/`RING_STRIDE`, and a 96-byte block write may be observed
        // half-landed; the depth and stride a stale L1 holds there are the
        // previous process's, which would make B scan words that are not slots.
        // One 4-byte store turns the ring on, and everything it turns on is this
        // installation's.
        let mark = timing.started();
        if dispatchable {
            // Clear every slot's generation word *before* the ring is visible.
            // L1 still holds whatever the previous installation left at these
            // offsets, and the consumer reads a slot's generation as soon as its
            // write pointer names it; a stale word must not be queued work. The
            // offset follows the record's layout, so every slot's word is
            // cleared rather than slot 0's alone.
            if index == 0 {
                for slot in 0..ring.depth {
                    device.write32(
                        u64::from(ring_generation_at(ring, slot, args_words as u32)),
                        0,
                    )?;
                }
            }
            // `RING_BASE` turns the ring on. One read of the descriptor word it
            // overwrites is the fence for the block, the slot tag and the
            // cleared generation words staged above, so B cannot see
            // `RING_BASE` while any of them is in flight.
            device.l1_fence()?;
            device.write32(descriptor_at(DESC_RING_BASE), ring.base)?;
            // The staged-word cache still says word 11 is the block's zero.
            device.forget_staged(descriptor_at(DESC_RING_BASE), 4);
        }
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
            let site_words = (crate::mir::McastSite::BYTES / 4) as usize;
            let mut words = Vec::with_capacity(module.mcast_sites as usize * site_words);
            for _ in 0..module.mcast_sites {
                let mut site = vec![0u32; site_words];
                site[(crate::mir::McastSite { base: 0 }.one() / 4) as usize] = 1;
                words.extend_from_slice(&site);
            }
            device.stage_words(u64::from(module.mcast_base), &words)?;
            device.note_site(module.mcast_base, module.mcast_sites);
            // The logical-to-physical map a rectangle or a neighbour is named
            // from. It is a property of the chip, not of the launch, so it is
            // staged with the programs; a coordinate the grid cannot hold
            // reads zero and is never named by a verified program.
            let mut table = vec![0u32; crate::mir::COORDS_WORDS];
            for y in 0..crate::mir::COORD_ROWS {
                for x in 0..crate::mir::COORD_COLUMNS {
                    let at = (y * crate::mir::COORD_COLUMNS + x) as usize;
                    if let Ok(tile) = device.tile_at(x, y) {
                        table[at] = u32::from(tile.packed());
                    }
                }
            }
            device.stage_words(u64::from(module.coords), &table)?;
        }
        if let Some(list) = list {
            device.stage_words(
                u64::from(groups_at + list_slot as u32 * GROUPS_STRIDE),
                list,
            )?;
            // The fan-out rectangles ride beside the worker list, after its
            // `GROUPS_STRIDE`-byte slot. Only the root fans out, so only it
            // holds them.
            device.stage_words(u64::from(groups_at + GROUPS_STRIDE), &fan_rect_words)?;
        }
        timing.add("tile tables+list", mark);

        let mark = timing.started();
        // Name every program of the launch. The words themselves come from the
        // module's DRAM record (`firmware/src/dispatch.rs`, `load_module`); the
        // host writes only where they go and what they read. B is dispatched
        // once and starts the enabled cores itself; the reader on B and the
        // writer on NC therefore run with the compute cores, not before or
        // after them.
        if !module.blackhole().reader.is_empty() {
            device.prepare(
                mailbox::launch::Mailbox::b(),
                slots[SLOT_READER as usize],
                module.blackhole().reader.len() as u32,
                reader_at,
            )?;
        }
        if !module.blackhole().writer.is_empty() {
            device.prepare(
                mailbox::launch::Mailbox::nc(),
                slots[SLOT_WRITER as usize],
                module.blackhole().writer.len() as u32,
                writer_at,
            )?;
        }
        for (thread, words) in cores.iter().enumerate() {
            if words.is_empty() {
                continue;
            }
            stage_role(
                device,
                thread,
                slots[ROLE_SLOT[thread] as usize],
                words,
                reader_at,
                module.program_end,
            )?;
        }
        // B's launch message, on every tile: the host names the reader here,
        // and the generation below is the only word a launch writes. The
        // dispatcher never rewrites it, so a tile started over the NoC runs the
        // same message the host staged.
        let mb = mailbox::launch::Mailbox::b();
        let (text, words) = if module.blackhole().reader.is_empty() {
            (0, 0)
        } else {
            (
                slots[SLOT_READER as usize],
                module.blackhole().reader.len() as u32,
            )
        };
        device.prepare(mb, text, words, reader_at)?;
        device.stage_words(mb.enables(), &[enables])?;
        timing.add("tile prepares+enables", mark);
        if !dispatchable {
            // Every program and launch word of this tile is staged; the
            // generation below is the store that lets a core read them, so the
            // tile is made to show them first (`l1_membar`, as before the setup
            // run).
            let mark = timing.started();
            device.l1_barrier()?;
            let generation = device.start(mb)?;
            launched.push((*tile, generation));
            timing.add("tile host start", mark);
        }
        if dispatchable {
            device.note_configured(*tile);
        }
    }
    timing.lap("install loop overhead");
    // A launch the host started on each tile directly (no dispatcher, no ring)
    // still enters the trail, so a stall on one of them names its module.
    if !dispatchable {
        if let Some(&(tile, generation)) = launched.first() {
            crate::device::note_launch(crate::device::LaunchRecord {
                seq: 0,
                module: module.hash,
                grid,
                tile: (tile.x(), tile.y()),
                slot: u32::MAX,
                generation,
                reuse: false,
            });
        }
    }
    // A reused ring needs no grid start at all: the root is already installed,
    // and this launch only names the grid's workers and count before the ring
    // slot carries it. Both stores are on the root, so the host cost is one
    // site's, not one per site, and the fan-out writes every worker's arguments
    // and generation over the NoC.
    if ring_reuse {
        if worker_list.len() as u64 * 4 > u64::from(GROUPS_STRIDE) {
            eprintln!(
                "libskamandros: the {} workers of grid {}x{} need {} bytes of list, more than the {GROUPS_STRIDE}-byte list region",
                worker_list.len(),
                grid[0],
                grid[1],
                worker_list.len() * 4,
            );
            return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
        }
        if fan_rect_words.len() as u64 * 4 + u64::from(GROUPS_STRIDE)
            > u64::from(crate::device::GROUPS_BYTES)
        {
            eprintln!(
                "libskamandros: the {} fan-out rectangles of grid {}x{} need {} bytes after the {GROUPS_STRIDE}-byte list, more than the {}-byte list region",
                fan_rect_words[0],
                grid[0],
                grid[1],
                fan_rect_words.len() * 4,
                crate::device::GROUPS_BYTES,
            );
            return Err(ttStatus::TT_ERROR_PROGRAM_AREA_SIZE);
        }
        device.select(dispatcher);
        let mark = timing.started();
        // The list and rectangles are a function of the grid, and the staging
        // cache compares them word by word when they are unchanged. The
        // comparison is the whole cost here (the writes are zero bytes), so a
        // launch of the grid the dispatcher already holds the plan for skips
        // it. A new installation stages them and records the grid.
        if device.root_plan() != Some(grid) {
            device.stage_words(u64::from(groups_at), &worker_list)?;
            device.stage_words(
                descriptor_at(DESC_WORKERS),
                &[groups_at, worker_list.len() as u32],
            )?;
            // The worker set changes with the grid even when the ring does not,
            // so the fan-out rectangles are restaged beside the list: a 1x1
            // launch installs none, and the next grid's root would otherwise
            // keep its empty list and fan out to nobody.
            device.stage_words(u64::from(groups_at + GROUPS_STRIDE), &fan_rect_words)?;
            device.stage_words(
                descriptor_at(DESC_FAN_RECTS),
                &[if fan_rect_words[0] == 0 {
                    0
                } else {
                    groups_at + GROUPS_STRIDE
                }],
            )?;
            device.note_root_plan(grid);
        }
        timing.add("root list", mark);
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
        device.note_staging(
            module.staging_at,
            module.staging_bytes,
            module.program_end,
            module.hash,
        );
        return dispatch_launch(device, module, params, grid, dispatcher, record, ring);
    }
    // Every tile is staged: start the grid from the root, or from every tile
    // when the module does not fit the dispatcher's descriptor, then join it.
    let mb = mailbox::launch::Mailbox::b();
    let mut pending = Pending::acks(launched);
    if dispatchable {
        device.select(dispatcher);
        if debug_enabled() {
            eprintln!(
                "libskamandros: staging launch from root ({}, {}): {} workers, dispatchable {}",
                dispatcher.x(),
                dispatcher.y(),
                worker_list.len(),
                dispatchable
            );
        }
        // Every program, argument word and descriptor of every tile is staged;
        // the generation is the store that lets B read this tile's, and each
        // tile's own fence before `RING_BASE` ordered its staging. No host poll
        // stands between the last tile's staging and the root's start.
        pending = if dispatchable {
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
            if debug_enabled() {
                eprintln!(
                    "[launch] install slot 0/{}: generation_at {:#x} done_at {:#x} -> generation {generation}",
                    ring.depth,
                    ring_generation_at(ring, 0, args_words as u32),
                    ring_done_at(ring, 0),
                );
            }
            // The generation words were cleared before `RING_BASE` became
            // visible; the fence flushes the staged argument, tag and descriptor
            // and the publication is the slot 0 generation written after it.
            device.l1_fence()?;
            device.write32(
                u64::from(ring_generation_at(ring, 0, args_words as u32)),
                generation,
            )?;
            device.l1_fence()?;
            device.stage_words(descriptor_at(DESC_RING_WPTR), &[1])?;
            device.note_root_plan(grid);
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
        } else {
            let generation = device.start(mb)?;
            crate::device::note_launch(crate::device::LaunchRecord {
                seq: 0,
                module: module.hash,
                grid,
                tile: (dispatcher.x(), dispatcher.y()),
                slot: u32::MAX,
                generation,
                reuse: false,
            });
            Pending::acks(vec![(dispatcher, generation)])
        };
    }
    // A launch of this module can now be fanned out on the card: every tile has
    // its descriptor, its arguments and its interface template; the programs
    // come from the module's DRAM record on the first generation.
    if dispatchable {
        device.note_installed(fingerprint);
        device.note_ring(ring);
    } else {
        device.forget_installed();
    }
    // The module's own plan is in the tiles' L1 either way (a host-started
    // launch stages the programs and the cbs just as the dispatcher does), so a
    // bulk transfer must stage above it in both cases. Recorded after the
    // branch, because `forget_installed` clears the record with the ring.
    device.note_staging(
        module.staging_at,
        module.staging_bytes,
        module.program_end,
        module.hash,
    );
    if debug_enabled() {
        eprintln!(
            "[launch] install done: {} tiles, ring {}, head {}",
            tiles.len(),
            if dispatchable { "staged" } else { "none" },
            device.ring_head(),
        );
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
) -> Result<Pending, ttStatus> {
    device.select(dispatcher);
    if debug_enabled() {
        eprintln!(
            "libskamandros: launch fanned out from tile ({}, {}) over {} tiles",
            dispatcher.x(),
            dispatcher.y(),
            grid[0] * grid[1]
        );
    }
    let mut timing = LaunchTiming::new(grid[0] * grid[1]);
    let writer = writer_offset(module.args_words);
    let depth = ring.depth;
    let mb = mailbox::launch::Mailbox::b();
    let slot = device.ring_head() % depth;
    let generation_at = ring_generation_at(ring, slot, module.args_words);
    let done_at = ring_done_at(ring, slot);
    if debug_enabled() {
        eprintln!(
            "[launch] ring slot {slot}/{depth}: generation_at {generation_at:#x} done_at {done_at:#x} head {} base {:#x} stride {}",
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
            device.read32(descriptor_at(DESC_RING_RPTR))?,
        );
        if let Err(status) = device.await_done(mb, done_at, previous, None) {
            eprintln!(
                "libskamandros: {status}: module {:#x} cannot reuse ring slot {slot} of {depth}: generation {previous} was never acknowledged (read pointer {}) after {:?}",
                module.hash,
                device.read32(descriptor_at(DESC_RING_RPTR))?,
                started.elapsed(),
            );
            return Err(status);
        }
        device.note_slot_acked(slot, previous);
    }
    timing.lap("reuse check");
    let slot_at = ring_slot_at(ring, slot);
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
    let generation_at = (ring_record_bytes(module.args_words) - 4) as usize;
    let cached = if tensors_live(device, module, params) {
        device.cached_slot_image(module.hash, params, grid, dispatcher)
    } else {
        None
    };
    let mut bytes = match cached {
        Some(bytes) => bytes,
        None => {
            let [args, writer_args] =
                args_for(device, module, params, grid, dispatcher)?.map(|(_, v)| v);
            let mut words = Vec::with_capacity(2 * writer as usize / 4 + 3);
            words.extend_from_slice(&args);
            // The reader array's padding to the writer's offset, and the
            // writer array's padding to the record's tag, are part of the one
            // burst.
            words.resize(writer as usize / 4, 0);
            words.extend_from_slice(&writer_args);
            words.resize(2 * writer as usize / 4, 0);
            words.push(record.endpoint);
            words.push(record.offset as u32);
            // The generation is patched per launch; the image is cached with
            // it zeroed, so the clone kept here stays a template.
            words.push(0);
            let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            device.note_slot_image(module.hash, params, grid, dispatcher, bytes.clone());
            bytes
        }
    };
    bytes[generation_at..generation_at + 4].copy_from_slice(&generation.to_le_bytes());
    timing.add("dispatcher args", mark);
    debug_assert_eq!(
        bytes.len() as u32,
        ring_record_bytes(module.args_words).next_multiple_of(32),
        "the record's tag and generation sit at the slot's record offset"
    );
    // The record and the write pointer are one strict-ordered sequence: the
    // pointer cannot be applied before the record it publishes, so the launch
    // needs no fence read, and both addresses are in one window so the second
    // store costs no retarget.
    let written = device.ring_head() + 1;
    timing.lap("record prepare");
    device.write_record_and_pointer(
        u64::from(slot_at),
        &bytes,
        descriptor_at(DESC_RING_WPTR),
        written,
    )?;
    timing.lap("record window");
    device.advance_ring(1);
    timing.finish("cached submit");
    // The trail entry for this launch: the stall report names the kernel it
    // was waiting on from here (`device::stall_class`).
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
    Ok(Pending::slot(
        dispatcher, done_at, generation, written, slot,
    ))
}

/// The enables bit of each role, in thread order.
const ROLE_ENABLE: [u32; 3] = [
    mailbox::launch::ENABLE_T0,
    mailbox::launch::ENABLE_T1,
    mailbox::launch::ENABLE_T2,
];

/// Place `words` in `thread`'s launch program slot and name it in that role's
/// launch message, with no generation: RISCV B writes the one that starts it.
fn stage_role(
    device: &mut Device,
    thread: usize,
    at: u32,
    words: &[u32],
    args_at: u32,
    program_end: u32,
) -> Result<(), ttStatus> {
    stage_at(device, thread, at, words, args_at, program_end)
}

/// [`stage_role`], at an explicit program-block address.
fn stage_at(
    device: &mut Device,
    thread: usize,
    text: u32,
    words: &[u32],
    args_at: u32,
    program_end: u32,
) -> Result<(), ttStatus> {
    // The only limit is the module's kernel config block: a role's program may
    // use every byte between its address and the launch arguments.
    let room = u64::from(program_end - text);
    if words.is_empty() || 4 * words.len() as u64 > room {
        eprintln!(
            "libskamandros: role {thread}'s program is {} words ({} bytes), but {room:#x} bytes separate {text:#x} from the launch arguments",
            words.len(),
            4 * words.len()
        );
        return Err(ttStatus::TT_ERROR_ROLE_PROGRAM_SIZE);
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
        (mb.trace(), 0),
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
    device
        .as_ref()
        .map(|device| device.architecture())
        .ok_or(ttStatus::TT_ERROR_NO_DEVICE)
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
    with_device(|d| Ok(d.dram_channels())).unwrap_or_default()
}
