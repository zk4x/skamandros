// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The device: `libttsim` through `dlopen`, one TLB window, DRAM and L1 access,
//! and starting a core on an image.
//!
//! A [`Device`] is opened as whichever architecture the target reports
//! ([`Architecture`]): the simulator's configuration space names it, and the
//! card's `GET_DEVICE_INFO` does. Blackhole is brought up completely; Quasar is
//! recognised with its fixed worker grid and DRAM table, and host bytes reach it
//! through tile-relative accesses (Quasar has no host TLB window here). The ARC,
//! mailbox layout, firmware and lowering are still Blackhole's alone.
//!
//! `libttsim` is a process-wide singleton with no context handle. Every contract
//! violation terminates the process (`_Exit`), so nothing here hands it an
//! address it does not decode: the window geometry is checked before each call,
//! the TLB configuration is the one the library accepts, and L1 access is
//! bounded by the open architecture's `L1_SIZE`.
//!
//! The simulator is loaded from `$TT_METAL_SIMULATOR` — the name tt-metal's own
//! runtime and the ttsim project use — or `libttsim_bh.so` in the current
//! directory. It is initialized once per process; [`Device`] can be dropped and
//! reopened without re-initializing it.

use std::collections::HashSet;
use std::ffi::{OsStr, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use libloading::{Library, Symbol};

use crate::kmd::{DEVICE_ID_BLACKHOLE, DEVICE_ID_QUASAR, Kmd, VENDOR_ID_TENSTORRENT};
use crate::status::ttStatus;
use tt_isa::arch::Arch;
use tt_isa::arch::blackhole::Blackhole;
use tt_isa::arch::blackhole::dram::{
    CHANNEL_BYTES as BLACKHOLE_CHANNEL_BYTES, Dram as BlackholeDram,
};
use tt_isa::arch::blackhole::l1;
use tt_isa::arch::blackhole::mailbox::{self, status};
use tt_isa::arch::blackhole::noc::NocCoord;
use tt_isa::arch::blackhole::noc::niu::Endpoint;
use tt_isa::arch::quasar::Quasar;
use tt_isa::arch::quasar::dram::{CHANNEL_BYTES as QUASAR_CHANNEL_BYTES, Dram as QuasarDram};
use tt_isa::arch::quasar::mailbox as quasar_mailbox;
use tt_isa::tensix::Core;

/// `RISC_SOFT_RESET_0`: the one register every Blackhole core and the backend
/// share. The crate names it only through [`Arch::reset`], which also holds the
/// bit of each core, so the two are looked up together.
fn soft_reset_register() -> u64 {
    Blackhole::reset(Core::B)
        .expect("Blackhole has a reset bit for B")
        .0
}

/// The reset bit of `core`. Every core this driver names is Blackhole's, so the
/// architecture's refusal is unreachable here.
fn soft_reset_mask(core: Core) -> u32 {
    Blackhole::soft_reset_mask(core).expect("Blackhole's core set is the driver's")
}

/// The chip architecture a [`Device`] is.
///
/// The choice is made once, when the device is opened, from the identity the
/// target reports: configuration space in the simulator and `GET_DEVICE_INFO`
/// through tt-kmd on the card. It is an enum rather than a generic parameter
/// because the C ABI has no place to name a type, and it is not a `&dyn Arch`:
/// that trait carries associated constants and is deliberately not object-safe
/// (`tt_isa::arch`).
///
/// Only Blackhole is brought up today. A Quasar names itself and its fixed
/// worker grid, but nothing below the device layer — no ARC, mailbox layout,
/// TLB window encoding or firmware — is written for it yet, so an operation
/// that would need one comes back [`ttStatus::TT_ERROR_UNSUPPORTED`] instead
/// of being run as though the chip were a Blackhole.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Architecture {
    /// Blackhole: [`DEVICE_ID_BLACKHOLE`].
    Blackhole,
    /// Quasar: [`DEVICE_ID_QUASAR`], whose vocabulary lives in
    /// `tt_isa::arch::quasar`.
    Quasar,
}

impl Architecture {
    /// The architecture a PCI device id names, or `None` if this build does not
    /// drive that chip.
    pub const fn from_device_id(id: u16) -> Option<Architecture> {
        match id {
            DEVICE_ID_BLACKHOLE => Some(Architecture::Blackhole),
            DEVICE_ID_QUASAR => Some(Architecture::Quasar),
            _ => None,
        }
    }

    /// The name tt-metal prints for this architecture.
    pub const fn name(self) -> &'static str {
        match self {
            Architecture::Blackhole => "Blackhole",
            Architecture::Quasar => "Quasar",
        }
    }

    /// The size of one tile's L1. Every host L1 access is checked against it,
    /// and the two architectures do not share the number.
    const fn l1_size(self) -> u64 {
        match self {
            Architecture::Blackhole => Blackhole::L1_SIZE,
            Architecture::Quasar => Quasar::L1_SIZE,
        }
    }
}

/// The logical grid of a chip whose descriptor lists no harvesting: the fixed
/// worker table, row-major, and the width of its first row.
///
/// Quasar has no ARC to ask and no harvested tile to skip, so its grid is the
/// descriptor's `functional_workers` table itself
/// (`tt_isa::arch::quasar::noc::grid::WORKERS`), not something a probe
/// discovers.
fn fixed_worker_grid(workers: &[(u8, u8)]) -> (Vec<NocCoord>, usize) {
    let tiles = workers
        .iter()
        .map(|&(x, y)| NocCoord::new(x, y).expect("a worker is a NoC coordinate"))
        .collect();
    let first_row = workers.first().map(|&(_, y)| y);
    let columns = workers
        .iter()
        .filter(|(_, y)| Some(*y) == first_row)
        .count();
    (tiles, columns)
}

/// The DRAM model of the open architecture.
///
/// The two architectures number their banks and describe their endpoints
/// differently — Blackhole compacts around a harvested bank and chooses a
/// port per NoC, Quasar has a fixed two-channel table and one NIU — so the
/// device holds the architecture's own [`Dram`](tt_isa::arch::blackhole::dram::Dram)
/// and resolves the few things the host path needs here.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DramModel {
    Blackhole(BlackholeDram),
    Quasar(QuasarDram),
}

impl DramModel {
    /// Bytes in one channel of this chip.
    fn channel_bytes(self) -> u64 {
        match self {
            DramModel::Blackhole(_) => BLACKHOLE_CHANNEL_BYTES,
            DramModel::Quasar(_) => QUASAR_CHANNEL_BYTES,
        }
    }

    /// The chip's enabled-channel word, for the mover's `USABLE` mailbox.
    fn enabled_mask(self) -> u32 {
        match self {
            DramModel::Blackhole(dram) => u32::from(dram.enabled_mask()),
            DramModel::Quasar(dram) => u32::from(dram.enabled_mask()),
        }
    }

    /// Every channel's logical index, in logical order.
    fn channels(self) -> Vec<u8> {
        match self {
            DramModel::Blackhole(dram) => dram.channels().map(|ch| ch.index()).collect(),
            DramModel::Quasar(dram) => dram.channels().map(|ch| ch.index()).collect(),
        }
    }

    /// The endpoint channel `index` is reached through from the host.
    ///
    /// Blackhole has two NoCs and a preferred endpoint for each; the host path
    /// here has always used NoC #0, so that is the one named. Quasar has one
    /// NIU, so its channel has a single endpoint.
    fn endpoint(self, index: u8) -> Option<NocCoord> {
        match self {
            DramModel::Blackhole(dram) => dram
                .channel(index)
                .map(|ch| ch.preferred(tt_isa::arch::blackhole::noc::niu::Niu::Noc0)),
            DramModel::Quasar(dram) => dram.channel(index).map(|ch| {
                let at = ch.preferred();
                NocCoord::new(at.x(), at.y()).expect("a DRAM endpoint is a NoC coordinate")
            }),
        }
    }
}

/// The environment variable that names the simulator's shared object:
/// tt-metal's own (`TT_METAL_SIMULATOR`, `TTSIM.md`).
pub const LIB_PATH_ENV: &str = "TT_METAL_SIMULATOR";

/// Where `libttsim` decodes chip 0's BARs, and where the TLB configuration
/// array lives. These are compile-time constants inside the library, not
/// values derived from configuration space.
const BAR0_BASE: u64 = 0x1_0000_0000;
const TLB_CONFIG_BASE: u64 = 0x1FC0_0000;

/// The one 2 MiB window this driver uses. Window 201 belongs to the kernel
/// driver, so it is never taken.
const WINDOW: u16 = 0;
const WINDOW_SIZE: u64 = 2 * 1024 * 1024;

/// AXI response ordering in a TLB configuration word (`IoOrdering`,
/// `io_window_config.hpp:32-36`): `Strict` completes in issue order, `Relaxed`
/// makes no promise. Host stores and the DMA engine read the same field, but
/// UMD gives a DMA window `Relaxed` (`create_dma_tlb_config`,
/// `pcie_protocol.cpp:352-360`) and its host windows `Strict`.
const STRICT_AXI: u64 = 1;
const RELAXED_AXI: u64 = 0;

/// The ARC's APB window: `ARC_APB_BAR0_XBAR_OFFSET_START`
/// (`blackhole_implementation.hpp:222`), the last MiB of BAR0, and the same
/// window over the NoC (`ARC_NOC_XBAR_ADDRESS_START`, `:237`).
///
/// Which one a write goes through is tt-metal's rule: the APB is reachable over
/// AXI only when the PCIe tile is at X 11
/// (`BlackholeTTDevice::is_arc_available_over_axi`, `blackhole_tt_device.cpp:296-303`).
const ARC_APB_BAR0: u64 = 0x1FF0_0000;
const ARC_APB_NOC: u64 = 0x8000_0000;

/// `ARC_FW_INT_ADDR` / `ARC_FW_INT_VAL` (`blackhole_implementation.hpp:255-256`):
/// the doorbell that wakes the ARC's message-queue handler.
const ARC_FW_INT_ADDR: u64 = 0x0003_0100;
const ARC_FW_INT_VAL: u32 = 65_536;

/// `NIU_CFG_NOC0_BAR_PCIE_ADDR` (`blackhole_implementation.hpp:266`) plus the
/// 0x100 tt-metal adds (`blackhole_tt_device.cpp:129`). Bit 14 is the
/// coordinate-translation enable. The low twelve bits are reserved — they carry
/// no coordinate (`NoC/MemoryMap.md:228-238`), so nothing reads a tile's X here.
const NIU_CFG_0: u64 = 0x1FD0_4100;

/// The PCIe tile NIU's `NOC_NODE_ID`: `NIU_CFG_NOC0_BAR_PCIE_ADDR + 0x44`
/// (`blackhole_implementation.hpp:298`, and `get_read_checking_offset`,
/// `:419-420`). Bits 0-5 are the NIU's X coordinate (`NoC/MemoryMap.md:174-186`),
/// and this is the register tt-metal reads with `get_pcie_x_coordinate`
/// (`blackhole_tt_device.cpp:290-292`) to decide whether the ARC answers over
/// AXI (`is_arc_available_over_axi`, `:296-303`).
const NIU_NODE_ID: u64 = 0x1FD0_4044;
// Both are registers of the same NIU, whose window starts at 0x1FD0_4000.
const _: () = assert!(NIU_NODE_ID + 0xBC == NIU_CFG_0);

/// `BlackholeArcMessageQueue` (`blackhole_arc_message_queue.hpp:51-58`): an
/// eight-word header of double-wrapping pointers, then two buffers of eight-word
/// entries, the requests and then the responses.
const ARC_QUEUE_HEADER_BYTES: u64 = 32;
const ARC_QUEUE_ENTRY_BYTES: u64 = 32;
/// The header's pointers, in words from the queue's base: request write,
/// response read, request read, response write.
const ARC_REQUEST_WPTR: u64 = 0;
const ARC_RESPONSE_RPTR: u64 = 1;
const ARC_REQUEST_RPTR: u64 = 4;
const ARC_RESPONSE_WPTR: u64 = 5;
/// The queue tt-metal sends on (`BlackholeArcMessageQueueIndex::APPLICATION`,
/// `blackhole_arc.hpp:49-54`).
const ARC_APPLICATION_QUEUE: u64 = 3;
/// `ARC_MSG_RESPONSE_OK_LIMIT` (`blackhole_implementation.hpp:258`): a response
/// status below it is a success, and its high half is the message's exit code.
const ARC_RESPONSE_OK_LIMIT: u32 = 240;

/// `AICLK_GO_BUSY` and `AICLK_GO_LONG_IDLE` (`arc_message_type`,
/// `blackhole_implementation.hpp:59-67`).
const AICLK_GO_BUSY: u32 = 0x52;
const AICLK_GO_LONG_IDLE: u32 = 0x54;
/// `AICLK_IDLE_VAL` (`blackhole_implementation.hpp:273`): the clock an
/// `AICLK_GO_LONG_IDLE` is confirmed against.
const AICLK_IDLE: u32 = 800;

/// `TelemetryTag::VCORE` (`telemetry.hpp`): core voltage in mV. It is not in
/// `tt_isa::arch::blackhole::arc::tag` yet, and is read here for the same reason
/// metalium-rs reads it: the ARC acknowledges a power-state message at once,
/// while the clock *and* the core voltage take tens of milliseconds to reach
/// their new values (measured 30-66 ms on p150a, `arc_msg.rs::set_busy`).
const TELEMETRY_VCORE: u16 = 6;

/// `ARC_MESSAGE_TIMEOUT` and `AICLK_TIMEOUT` (`umd/device/utils/timeouts.hpp:12,25`).
const ARC_MESSAGE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1_000);
/// How long AICLK/VCORE may take to reach a stable value after a power-state
/// message, and how often they are sampled. The silence the ARC returns means
/// only that the firmware accepted the request: the clock and voltage are
/// separate rails that settle over tens of milliseconds. Compute issued in that
/// window runs at the idle point, where the Matrix Unit's `Src` reads are
/// unreliable on silicon, so the operation is not complete until both rails are
/// stable.
const POWER_SETTLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
const POWER_SETTLE_POLL: std::time::Duration = std::time::Duration::from_millis(5);
/// After this long without a change, a value that never moved is accepted as
/// already settled (the chip was already at the requested operating point).
const POWER_SETTLE_GRACE: std::time::Duration = std::time::Duration::from_millis(200);
/// `DRAM_TRAINING_TIMEOUT` (`umd/device/utils/timeouts.hpp:22`), the bound on
/// waiting for a channel's firmware training.
const DRAM_TRAINING_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);
/// A trained GDDR channel's two-bit state in `GDDR_STATUS`
/// (`FirmwareInfoProvider::get_modern_dram_statuses`,
/// `firmware_info_provider.cpp:470-488`); `0b10` and `0b11` are failures, which
/// is what testing the high bit finds, and `0b00` is still training.
const GDDR_TRAINED: u32 = 0b01;
const GDDR_FAILED: u32 = 0b10;

/// The cadence of a silicon poll: tt-metal's `poll_until` busy-polls for
/// `busy_poll_window` and then sleeps `poll_interval` between reads
/// (`umd/device/common/utils.hpp:136-159`; the ARC startup uses 1 ms and 10 µs,
/// `blackhole_tt_device.cpp:184-195`). Every read is a PCIe round trip on the
/// tile whose cores the poll is waiting for, so an unpaced loop is traffic
/// against the kernel it is waiting on.
const POLL_BUSY_WINDOW: std::time::Duration = std::time::Duration::from_millis(1);
const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_micros(10);

/// How long the ARC is given to come up.
///
/// tt-metal waits up to `ARC_STARTUP_TIMEOUT` = 300 s for the same status
/// (`timeouts.hpp:14`). The bound here is for the one case that needs it: the
/// first open after a board reset, when the ARC has not started yet and its
/// L1 reads all-ones, which is indistinguishable from a wedge on a single
/// read. A card the driver already brought up answers on the first poll, so
/// the wait costs nothing there.
const ARC_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// The interval between two reads of the ARC's boot-status word.
const ARC_READY_POLL: std::time::Duration = std::time::Duration::from_micros(100);

/// The two values a host-to-device L1 barrier alternates through, tt-metal's
/// `MemBarFlag { SET = 0xaa, RESET = 0xbb }`
/// (`umd/device/types/cluster_types.hpp:106-109`) written to
/// [`tt_isa::arch::blackhole::mailbox::BARRIER`].
const L1_BARRIER_SET: u32 = 0xAA;
const L1_BARRIER_RESET: u32 = 0xBB;
/// How many times the L1 barrier word is read before the tile is declared not to
/// answer. A flush is one or two round trips.
const L1_BARRIER_POLLS: u32 = 1000;

/// Pages of a `pages`-page striped tensor that land on the channel at
/// `position` of `count` channels: every channel takes `pages / count`, and
/// the first `pages % count` take one more. [`Device::alloc_interleaved`]
/// books the same share on every channel, and `dram_write_interleaved`'s
/// `base[bank] + (index / channels) * page` addressing lands exactly these
/// pages there, so the booking and the bytes agree page for page.

/// First DRAM byte this driver hands out.
/// tt-metal reserves the bottom of every channel for the DRAM barrier (one
/// alignment word at offset 0), the profiler block (empty in a build without
/// Tracy) and the device-print dispatch region (`DRAM_ALIGNMENT + 1 MiB`), so
/// its `UNRESERVED` base is `0x10_0080` — 128 bytes and a mebibyte
/// (`bh_hal.cpp:33-83`, `:329-332`). This driver writes none of those regions,
/// but starting above them keeps its data out of anything the card's own
/// dispatch would touch.
const DRAM_FIRST: u64 = 0x10_0080;

/// Bit 63 of a handle: a striped tensor, not a DRAM address.
///
/// A DRAM address is `channel * CHANNEL_BYTES + offset` with at most eight
/// channels of 4 GiB, so bit 63 is never set on a real address.
const INTERLEAVED_TAG: u64 = 1 << 63;

/// A tensor whose pages are striped across the DRAM channels. See
/// [`Device::alloc_interleaved`].
pub struct Interleaved {
    /// Bytes in one page.
    pub page: u32,
    /// The first page's offset in every channel: one base, the same in all of
    /// them, so a launch names a tensor with one 32-bit word instead of a
    /// per-channel table. Fits because a channel is under 4 GiB
    /// (`CHANNEL_BYTES` is `0xFF00_0000` on Blackhole, `1 << 30` on Quasar).
    pub base: u32,
    /// Total bytes the allocation was asked for. [`Device::free_tensor`]
    /// recomputes the per-channel share from this and `page`, exactly as
    /// [`Device::alloc_interleaved`] booked it.
    pub bytes: usize,
    /// A freed handle's slot stays as a tombstone, so a handle never names a
    /// different tensor later; [`Device::interleaved_at`] hides dead slots, so
    /// every transfer and launch path refuses a freed handle.
    pub live: bool,
}

/// The most one PCIe DMA transfer moves: UMD's "512KB is the empirical sweet
/// spot for per-chunk DMA throughput" (`pci_device.cpp:1045-1050`).
const DMA_CHUNK: usize = 512 * 1024;

/// Transfers at or above this many bytes go through the DMA engine. Below it
/// the fixed cost of a doorbell and a completion poll is more than the window
/// copy it replaces.
const DMA_MIN: usize = 4096;

/// Whether host transfers use the PCIe DMA engine.
///
/// The transcription of `BlackholeDmaTransfer::h2d_start` is in
/// [`crate::kmd::Kmd::dma_h2d`] and every register write matches UMD
/// (`blackhole_dma_transfer.cpp:44-80`), including the completion word
/// (`0xfaca`, host memory, `dma_completion.hpp:14-20`) and the 512 KiB host
/// buffer. What does not match is the outcome: on this board the engine never
/// writes the completion word (`flag=0x0`, `en=0x1`, measured over both the
/// session window and a window allocated for the engine alone, with the
/// configuration verified and the window configured `Relaxed` as UMD's
/// `create_dma_tlb_config` does). The destination is a 2 MiB BAR0 window's AXI
/// address, exactly what UMD hands the engine on Blackhole
/// (`get_dma_tlb_size` is 2 MiB, `TLB_BASE_2M = 0`, `pcie_protocol.cpp:52-61`),
/// so the remaining difference is in the engine's bring-up, not in the address.
const DMA_ENABLED: bool = false;

/// How many times a DMA window's configuration is read back before the card is
/// declared not to have taken it.
const CONFIG_POLLS: u32 = 1000;

/// Simulated cycles one core may take to answer before it is declared stuck.
///
/// On silicon there are no simulated cycles, so the same number is read as
/// nanoseconds and floored at [`SILICON_MIN_WAIT`] (`tt-device`
/// `core_control.rs:489-521`).
pub const BUDGET: u64 = 400_000;

/// [`BUDGET`], settable for a diagnostic run: `SKAM_SIM_BUDGET` overrides the
/// 400 000 simulated cycles.
///
/// The fixed constant makes every body longer than a few hundred thousand
/// simulated cycles ungateable on the simulator, which is how a compiler defect
/// and two chunk-path gates ended up with no
/// device-free reproducer at all — every attempt had to spend a card run on a
/// shape that a wedge could take with it. The budget is a *hang detector*, not
/// a correctness bound: raising it cannot make a wrong answer right, it only
/// lets a long body finish. On silicon this number is nanoseconds and floored
/// at [`SILICON_MIN_WAIT`] (`SILICON_LAUNCH_TIMEOUT` bounds a launch there), so
/// the override is read here and used by the same sites.
#[must_use]
pub fn budget() -> u64 {
    static OVERRIDE: OnceLock<u64> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("SKAM_SIM_BUDGET")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&cycles| cycles > 0)
            .unwrap_or(BUDGET)
    })
}

/// What an expired launch wait means, read from the two words the tile holds.
///
/// The two cases used to share one message that called both "a budget, not a
/// wall clock", and that misnaming is what made a launch-path wedge look like a
/// body that outran a budget (the chunk suite: the
/// awaited word static at 0, the tile in `RUNNING`, and the body bit-exact in
/// its own process). A core still in [`status::RUNNING`] with the awaited word
/// at 0 was never *given* this generation — no budget would have finished it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Expiry {
    /// The awaited word was never written and the firmware has only reached
    /// `RUNNING`: the launch did not reach the core. The launch/dispatch path,
    /// not the body.
    NeverStarted,
    /// The firmware is past `RUNNING` (working, done, or mid-word) and the body
    /// has not finished: a budget, not a wall clock.
    BodyOutranBudget,
}

impl Expiry {
    /// The sentence both the simulator and the silicon timeout reports append.
    #[must_use]
    pub(crate) fn why(self) -> &'static str {
        match self {
            Expiry::NeverStarted => {
                "the launch never reached the core: the awaited word is still 0 and the tile is \
                 in RUNNING, so no budget would have completed it — this is the launch/dispatch \
                 path, not a body that outran a budget"
            }
            Expiry::BodyOutranBudget => {
                "the tile is past RUNNING and the body has not finished: this is a budget, not a \
                 wall clock — a body this long cannot be gated on the simulator"
            }
        }
    }
}

/// [`Expiry`] from the awaited word and the tile's status word.
#[must_use]
pub(crate) fn classify_expiry(held: u32, state: u32) -> Expiry {
    if held == 0 && state == status::RUNNING {
        Expiry::NeverStarted
    } else {
        Expiry::BodyOutranBudget
    }
}

/// The shortest wall-clock wait on silicon, whatever the budget says.
///
/// A budget is written in simulated cycles, and converted at a nominal 1 GHz —
/// so the gates' 400 000 cycles would be 0.4 ms, less than a handful of MMIO
/// round trips through a TLB window. The floor makes a silicon timeout mean "the
/// core is not doing this" rather than "the host asked too quickly".
pub const SILICON_MIN_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// How long a launch may take on silicon before the host calls it stuck.
///
/// A launch is not a mailbox the firmware answers in microseconds: the bound has
/// to cover the longest kernel, and a single-tile dense projection reads its
/// weight one page at a time — the lm head is 7,760 output tiles times 160
/// K-blocks, 1.24 M page pairs, which does not finish inside
/// [`SILICON_MIN_WAIT`]. Sixty seconds is far above any kernel this compiler
/// emits and still short enough that a genuinely stuck core is reported within
/// one run. The simulator keeps its own bound, since its wall clock is not the
/// model's.
pub const SILICON_LAUNCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// How long a launch may make no progress before it is named as stalled.
///
/// The outer bound ([`SILICON_LAUNCH_TIMEOUT`]) has to cover the longest launch,
/// so a wedge inside it is a bare `TT_ERROR_FIRMWARE_TIMEOUT` sixty seconds
/// later. This is the inner bound: every role bumps its tile's [`PROGRESS`]
/// counter at each cb page circular-buffer operation, and a wait whose sum across the grid has
/// not moved for this long is stalled, whatever the launch's total time.
///
/// Five seconds is far longer than the gap between two page circular-buffer operations of any
/// launch this compiler emits — the reader and writer hand off at least one page
/// per DRAM page (>= 1 KiB, tens of microseconds), and the compute roles'
/// circular-buffer operations bracket every kernel — and far shorter than the sixty-second outer
/// bound it is meant to pre-empt. tt-metal's own watchdog fires around one
/// second; this sits above that so it reports *our* wait with the words that
/// matter rather than racing the firmware.
pub const STALL_PROGRESS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// How often a launch wait samples the grid's [`PROGRESS`] sum while it waits.
///
/// [`STALL_PROGRESS_TIMEOUT`] is 25 samples at this cadence, and the last 40 are
/// kept for the wedge marker: eight seconds of history, the stretch just before a
/// stall. A sample is one read per tile, five times a second, which is nothing
/// beside the wait's own poll loop and runs only on silicon.
pub const STALL_SAMPLE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(200);

/// The per-tile progress counter the role programs bump at every cb page
/// circular-buffer operation (`riscv::cb::push_back`/`pop_front`, `src/riscv.rs`).
///
/// One word in the tile's mailbox page, at the same L1 offset on every tile, so
/// the host reads it with the plain [`Device::read32`] it already uses and no
/// launch message has to name it. `0x80` is the first free word after the
/// single-core mailbox's header (`0x00..0x78`), the host's barrier word
/// (`0x7C`) and the core-info block (`0x100`, `src/mir.rs`), and below the dump
/// area (`0x2000`).
pub const PROGRESS: u64 = mailbox::MAILBOX_BASE + 0x80;

/// The launch bound a diagnostic run asks for, `SKAM_LAUNCH_TIMEOUT_MS`.
///
/// The default has to cover the longest kernel, which puts a stuck one past a
/// harness cap of a few seconds; a diagnostic run sets this so the existing
/// timeout dump is printed before the harness kills the process. Unset in every
/// ordinary launch.
fn launch_timeout() -> std::time::Duration {
    static TIMEOUT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        std::env::var("SKAM_LAUNCH_TIMEOUT_MS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|millis| *millis != 0)
            .map(std::time::Duration::from_millis)
            .unwrap_or(SILICON_LAUNCH_TIMEOUT)
    })
}

/// Is the stall dump on (`SKAM_STALL_DUMP=1`)?
///
/// Read once, like every other switch on a wait: the flag is consulted only
/// when a wait has already failed, but a diagnostic run turns it on for the
/// whole process and the wait path must not scan the environment per poll.
fn stall_dump_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SKAM_STALL_DUMP").is_ok_and(|value| value == "1"))
}

/// Simulated cycles advanced between two polls of a mailbox word.
const CYCLES_PER_POLL: u32 = 512;

type DmaRead = unsafe extern "C" fn(u64, *mut c_void, u32);
type DmaWrite = unsafe extern "C" fn(u64, *const c_void, u32);
type FnInit = unsafe extern "C" fn();
type FnSetDma = unsafe extern "C" fn(DmaRead, DmaWrite);
type FnConfigRd32 = unsafe extern "C" fn(u32, u32) -> u32;
type FnMemRd = unsafe extern "C" fn(u64, *mut c_void, u32);
type FnMemWr = unsafe extern "C" fn(u64, *const c_void, u32);
type FnTileRd = unsafe extern "C" fn(u32, u32, u64, *mut c_void, u32);
type FnTileWr = unsafe extern "C" fn(u32, u32, u64, *const c_void, u32);
type FnClock = unsafe extern "C" fn(u32);

/// The loaded simulator, with the entry points this driver calls.
struct Lib {
    pci_config_rd32: FnConfigRd32,
    pci_mem_rd_bytes: FnMemRd,
    pci_mem_wr_bytes: FnMemWr,
    tile_rd_bytes: FnTileRd,
    tile_wr_bytes: FnTileWr,
    clock: FnClock,
    /// Kept alive alongside the function pointers above.
    _library: Library,
}

// The library is loaded once and its entry points are plain `extern "C"`
// functions. There is no device state in this struct, so moving it between
// threads is sound; the device state lives behind the runtime's mutex.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

impl Lib {
    /// `dlopen` the simulator and resolve the entry points. The library is
    /// initialized on the first successful load, once per process.
    fn open(path: &OsStr) -> Result<&'static Lib, ttStatus> {
        static LIB: OnceLock<Result<&'static Lib, ttStatus>> = OnceLock::new();
        LIB.get_or_init(|| Self::load(path))
            .as_ref()
            .map(|lib| *lib)
            .map_err(|e| *e)
    }

    fn load(path: &OsStr) -> Result<&'static Lib, ttStatus> {
        // SAFETY: the caller named a libttsim shared object; loading a shared
        // object runs its initializers, which is what the caller asked for.
        let library = unsafe { Library::new(path) }.map_err(|e| {
            let status = ttStatus::TT_ERROR_DLOPEN;
            eprintln!(
                "libskamandros: {status}: cannot load the simulator shared object {}: {e}",
                PathBuf::from(path).display()
            );
            status
        })?;
        macro_rules! sym {
            ($name:literal) => {{
                let s: Symbol<'_, _> = unsafe { library.get(concat!($name, "\0").as_bytes()) }
                    .map_err(|e| {
                        let status = ttStatus::TT_ERROR_DLSYM;
                        eprintln!(
                            "libskamandros: {status}: the simulator library has no entry point \
                             `{}`: {e}",
                            $name
                        );
                        status
                    })?;
                *s
            }};
        }
        let set_dma: FnSetDma = sym!("libttsim_set_pci_dma_mem_callbacks");
        let init: FnInit = sym!("libttsim_init");
        let lib = Lib {
            pci_config_rd32: sym!("libttsim_pci_config_rd32"),
            pci_mem_rd_bytes: sym!("libttsim_pci_mem_rd_bytes"),
            pci_mem_wr_bytes: sym!("libttsim_pci_mem_wr_bytes"),
            tile_rd_bytes: sym!("libttsim_tile_rd_bytes"),
            tile_wr_bytes: sym!("libttsim_tile_wr_bytes"),
            clock: sym!("libttsim_clock"),
            _library: library,
        };
        // Callbacks must be installed before `init`, and there is no way to
        // tell the library "no": the baseline performs no DMA, so a callback
        // here means a descriptor named host memory by mistake.
        // SAFETY: both are `extern "C"` functions of the required signatures,
        // and the simulator is not running yet.
        unsafe { set_dma(dma_read_unexpected, dma_write_unexpected) };
        // SAFETY: this is the first and only init of the process.
        unsafe { init() };
        Ok(Box::leak(Box::new(lib)))
    }

    fn config_rd32(&self, bdf: u32, offset: u32) -> u32 {
        // SAFETY: the simulator is initialized and an absent slot reads
        // all-ones rather than faulting.
        unsafe { (self.pci_config_rd32)(bdf, offset) }
    }

    fn mem_write(&self, paddr: u64, bytes: &[u8]) {
        debug_assert!(!bytes.is_empty() && bytes.len() <= u32::MAX as usize);
        // SAFETY: every caller has validated the address against the decode map.
        unsafe { (self.pci_mem_wr_bytes)(paddr, bytes.as_ptr().cast(), bytes.len() as u32) };
    }

    fn mem_read(&self, paddr: u64, out: &mut [u8]) {
        debug_assert!(!out.is_empty() && out.len() <= u32::MAX as usize);
        // SAFETY: as above.
        unsafe { (self.pci_mem_rd_bytes)(paddr, out.as_mut_ptr().cast(), out.len() as u32) };
    }

    /// Write one tile's bytes by NoC coordinate: L1, a tile register or a DRAM
    /// channel, without a TLB window.
    fn tile_write(&self, tile: NocCoord, address: u64, bytes: &[u8]) {
        debug_assert!(!bytes.is_empty() && bytes.len() <= u32::MAX as usize);
        // SAFETY: the coordinate and address name a tile the model has, and the
        // buffer is valid for its length.
        unsafe {
            (self.tile_wr_bytes)(
                u32::from(tile.x()),
                u32::from(tile.y()),
                address,
                bytes.as_ptr().cast(),
                bytes.len() as u32,
            )
        };
    }

    /// Read one tile's bytes by NoC coordinate. See [`Lib::tile_write`].
    fn tile_read(&self, tile: NocCoord, address: u64, out: &mut [u8]) {
        debug_assert!(!out.is_empty() && out.len() <= u32::MAX as usize);
        // SAFETY: as above.
        unsafe {
            (self.tile_rd_bytes)(
                u32::from(tile.x()),
                u32::from(tile.y()),
                address,
                out.as_mut_ptr().cast(),
                out.len() as u32,
            )
        };
    }

    fn clock(&self, n: u32) {
        // SAFETY: the simulator is initialized and calls are serialized.
        unsafe { (self.clock)(n) };
    }
}

/// A misdirected DMA is a bug in the code that programmed the device, and
/// there is no way to report it to the library. Stop.
unsafe extern "C" fn dma_read_unexpected(paddr: u64, _dst: *mut c_void, size: u32) {
    eprintln!(
        "libskamandros: the device attempted a DMA read of {size} bytes at host address {paddr:#x}"
    );
    std::process::abort()
}

/// Which transport a [`Device`] sits on.
///
/// The two differ in a handful of calls — configuration read, register and
/// window access, the tile-relative access Quasar uses, and a clock step — and
/// in nothing else, so the choice is one field rather than two device types.
/// Each variant is constructed by its own `open`.
enum Link {
    /// The simulator: the `dlopen`ed `libttsim` named by `$TT_METAL_SIMULATOR`,
    /// its entry points resolved once.
    Sim(&'static Lib),
    /// `/dev/tenstorrent/N` through tt-kmd, opened by [`Device::open_hardware`].
    Driver(Kmd),
}

impl Link {
    /// Device registers: the TLB configuration array, the PCIe NIU's
    /// configuration word, the ARC's APB doorbell. Uncached on the card: these
    /// are registers, and a merged or reordered store is silent corruption.
    fn mem_write(&self, paddr: u64, bytes: &[u8]) {
        match self {
            Link::Sim(lib) => lib.mem_write(paddr, bytes),
            Link::Driver(kmd) => {
                let offset = bar0_offset(paddr).expect("a BAR0 address this driver wrote");
                kmd.bar0_write(offset, bytes)
                    .expect("a BAR0 address this driver wrote");
            }
        }
    }

    fn mem_read(&self, paddr: u64, out: &mut [u8]) {
        match self {
            Link::Sim(lib) => lib.mem_read(paddr, out),
            Link::Driver(kmd) => {
                let offset = bar0_offset(paddr).expect("a BAR0 address this driver read");
                kmd.bar0_read(offset, out)
                    .expect("a BAR0 address this driver read");
            }
        }
    }

    /// Window bytes: L1 and DRAM through the tile-addressed TLB aperture.
    /// Write-combined on the card, and fenced by the link once a write is out.
    fn bulk_write(&self, paddr: u64, bytes: &[u8]) {
        match self {
            Link::Sim(lib) => lib.mem_write(paddr, bytes),
            Link::Driver(kmd) => {
                let offset = bar0_offset(paddr).expect("a BAR0 address this driver wrote");
                kmd.window_write(offset, bytes)
                    .expect("a BAR0 address this driver wrote");
            }
        }
    }

    fn bulk_read(&self, paddr: u64, out: &mut [u8]) {
        match self {
            Link::Sim(lib) => lib.mem_read(paddr, out),
            Link::Driver(kmd) => {
                let offset = bar0_offset(paddr).expect("a BAR0 address this driver read");
                kmd.window_read(offset, out)
                    .expect("a BAR0 address this driver read");
            }
        }
    }

    /// One tile's bytes by coordinate, for an architecture with no TLB window
    /// of its own.
    ///
    /// Quasar has no host TLB path (`NUM_NOCS 1` and no `TLB_*` block in
    /// `tt_isa::arch::quasar`), and tt-umd's Quasar simulator device reaches
    /// L1 and DRAM through `libttsim_tile_*_bytes`, not through BAR0
    /// (`tt_sim_tt_device.cpp`, `tile_write_bytes`). Silicon would need a
    /// driver path that does not exist yet, so the card link refuses.
    fn tile_write(&self, tile: NocCoord, address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
        match self {
            Link::Sim(lib) => {
                lib.tile_write(tile, address, bytes);
                Ok(())
            }
            Link::Driver(_) => {
                let status = ttStatus::TT_ERROR_UNSUPPORTED;
                eprintln!(
                    "libskamandros: {status}: tile-relative access is the simulator's only path, and this device is the card: {} bytes at {address:#x} on tile ({}, {})",
                    bytes.len(),
                    tile.x(),
                    tile.y()
                );
                Err(status)
            }
        }
    }

    fn tile_read(&self, tile: NocCoord, address: u64, out: &mut [u8]) -> Result<(), ttStatus> {
        match self {
            Link::Sim(lib) => {
                lib.tile_read(tile, address, out);
                Ok(())
            }
            Link::Driver(_) => {
                let status = ttStatus::TT_ERROR_UNSUPPORTED;
                eprintln!(
                    "libskamandros: {status}: tile-relative access is the simulator's only path, and this device is the card: {} bytes at {address:#x} on tile ({}, {})",
                    out.len(),
                    tile.x(),
                    tile.y()
                );
                Err(status)
            }
        }
    }

    /// The wait budget, and how the device advances time.
    ///
    /// The simulator advances only inside [`Link::clock`]; silicon advances on its
    /// own, so the same budget is read as nanoseconds and floored at
    /// [`SILICON_MIN_WAIT`]. That is the port of `tt-device`'s rule
    /// (`core_control.rs:489-521`): a budget written in simulated cycles is a
    /// fraction of a millisecond on silicon — less than a handful of MMIO round
    /// trips — and a caller needs a wall-clock deadline instead.
    fn clock(&self, n: u32) {
        match self {
            Link::Sim(lib) => lib.clock(n),
            // Nothing to do: time passes by itself on silicon.
            Link::Driver(_) => {}
        }
    }

    /// The TLB window this session writes: window 0 in the simulator, and the
    /// index the driver arbitrated on the card.
    fn window(&self) -> u16 {
        match self {
            Link::Sim(_) => WINDOW,
            Link::Driver(kmd) => kmd.window() as u16,
        }
    }

    /// The window the PCIe DMA engine writes through (its own, never the
    /// host's; on the simulator the one window).
    fn dma_window(&self) -> u16 {
        match self {
            Link::Sim(_) => WINDOW,
            Link::Driver(kmd) => kmd.dma_window() as u16,
        }
    }

    /// The window the launch path polls a completion through (its own on the
    /// card, kept configured for the read; on the simulator the one window).
    fn poll_window(&self) -> u16 {
        match self {
            Link::Sim(_) => WINDOW,
            Link::Driver(kmd) => kmd.poll_window() as u16,
        }
    }

    fn is_simulated(&self) -> bool {
        matches!(self, Link::Sim(_))
    }
}

impl Device {
    /// Is this device the simulator?
    ///
    /// The two targets differ in what a program may write: the unpacker's
    /// tile-descriptor tail is written on the card and refused by `ttsim`, so
    /// a launch stages [`crate::module::Module::silicon_cores`] here and
    /// [`crate::module::Module::cores`] on the simulator.
    pub fn is_simulated(&self) -> bool {
        self.link.is_simulated()
    }

    /// Host memory pinned for the card's NoC, or the reason there is none.
    ///
    /// The simulator serves no host DMA (it has no host-region callbacks
    /// bound), so only the driver link can pin.
    pub(crate) fn host_dma_buffer(&self, bytes: usize) -> Result<crate::kmd::HostDma, ttStatus> {
        match &self.link {
            Link::Driver(kmd) => kmd.allocate_host_dma(bytes),
            Link::Sim(_) => {
                let status = ttStatus::TT_ERROR_UNSUPPORTED;
                eprintln!(
                    "libskamandros: {status}: the simulator serves no host DMA, so {bytes} bytes cannot be pinned"
                );
                Err(status)
            }
        }
    }

    /// Has any launch been started on this device?
    ///
    /// A data-mover upload replaces `exec_b`/`exec_nc` on its tile and relies on
    /// the next `start_executors` to put them back, which is only sound while
    /// nothing has launched: on a tile that is already running kernels, booting
    /// the movers and then the executors again is the swap that hung the first
    /// forward pass. Bulk transfers therefore belong to the load, before the
    /// first generation, and the window carries everything after it.
    pub(crate) fn launches_started(&self) -> bool {
        self.launch_seq != 0
    }

    /// The architecture this device was opened as.
    pub fn arch(&self) -> Architecture {
        self.arch
    }

    /// This chip's DRAM model, if its architecture has one.
    fn dram(&self) -> Result<DramModel, ttStatus> {
        self.dram.ok_or_else(|| {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: this {} device has no DRAM model yet, so no channel can \
                 be named",
                self.arch.name()
            );
            status
        })
    }
}

/// A BAR0-relative offset from the address the window accessors use.
///
/// Everything above the link names a *physical* BAR0 address — `BAR0_BASE` plus
/// the BAR offset — because that is what `libttsim` decodes. The driver maps BAR0
/// itself, so the base is subtracted once, here, with the range checked: an
/// address off the mapping is a bug in this driver, not a device fault.
fn bar0_offset(paddr: u64) -> Result<u64, ttStatus> {
    let offset = paddr.wrapping_sub(BAR0_BASE);
    if paddr < BAR0_BASE || offset >= crate::kmd::BAR0_BYTES {
        let status = ttStatus::TT_ERROR_BAR0_NOT_DECODED;
        eprintln!(
            "libskamandros: {status}: BAR0 starts at {BAR0_BASE:#x} and is {} bytes, so {paddr:#x} is off the mapping",
            crate::kmd::BAR0_BYTES
        );
        return Err(status);
    }
    Ok(offset)
}

unsafe extern "C" fn dma_write_unexpected(paddr: u64, _src: *const c_void, size: u32) {
    eprintln!(
        "libskamandros: the device attempted a DMA write of {size} bytes at host address {paddr:#x}"
    );
    std::process::abort()
}

/// One image: the core it runs on, its bytes, and where it is loaded in L1.
///
/// The bytes are the firmware `build.rs` produced from `firmware/` and judged
/// instruction by instruction, so an image here is known to be executable before
/// anything runs it. That is what makes `libskamandros.so` self-contained: the consumer's
/// build needs neither the RISC-V target nor `llvm-objcopy`, only this crate's
/// build did.
#[cfg(feature = "firmware")]
pub type Image = (Core, &'static [u8], u64);

/// Where `link.x` places an image: RISCV T0's default reset PC, which every image
/// but the role images and the per-core probes uses.
///
/// A literal because `Arch::default_reset_pc` is not a `const fn`; the test
/// below pins it to the architecture's answer.
#[cfg(test)]
pub const LOAD_ADDRESS: u64 = 0x0_6000;

/// The three role images -- unpack on T0, math on T1, pack on T2 -- each linked
/// at its own slot (`tt_isa::arch::blackhole::l1::roles`), so all three fit in one tile's L1 at
/// once and each starts through its reset-PC override.
#[cfg(all(test, feature = "firmware"))]
pub const ROLES: [Image; 3] = [
    (
        Core::T0,
        include_bytes!(env!("FIRMWARE_ROLE_T0")),
        tt_isa::arch::blackhole::l1::roles::BASE[0],
    ),
    (
        Core::T1,
        include_bytes!(env!("FIRMWARE_ROLE_T1")),
        tt_isa::arch::blackhole::l1::roles::BASE[1],
    ),
    (
        Core::T2,
        include_bytes!(env!("FIRMWARE_ROLE_T2")),
        tt_isa::arch::blackhole::l1::roles::BASE[2],
    ),
];

/// The program executor: reads a staged program's address, length and arguments
/// from the mailbox, invalidates the I-cache and calls it.
#[cfg(feature = "firmware")]
pub const EXEC_B: &[u8] = include_bytes!(env!("FIRMWARE_EXEC_B"));

/// The three role executors -- unpack on T0, math on T1, pack on T2 -- each
/// linked at its role slot. They read their own role mailbox and call the
/// program with `a0` at its arguments, the way tt-metal's firmware calls a
/// kernel; nothing is pushed.
#[cfg(feature = "firmware")]
pub const EXEC_ROLES: [Image; 3] = [
    (
        Core::T0,
        include_bytes!(env!("FIRMWARE_EXEC_T0")),
        tt_isa::arch::blackhole::l1::roles::BASE[0],
    ),
    (
        Core::T1,
        include_bytes!(env!("FIRMWARE_EXEC_T1")),
        tt_isa::arch::blackhole::l1::roles::BASE[1],
    ),
    (
        Core::T2,
        include_bytes!(env!("FIRMWARE_EXEC_T2")),
        tt_isa::arch::blackhole::l1::roles::BASE[2],
    ),
];

/// RISCV NC's executor: the writer's program, called the way the TRISCs call
/// theirs. NC cannot invalidate its own cache, so `exec_b` invalidates it before
/// each launch; the image runs from `dm_nc`'s slot behind a jump at NC's reset
/// PC.
#[cfg(feature = "firmware")]
pub const EXEC_NC: &[u8] = include_bytes!(env!("FIRMWARE_EXEC_NC"));

/// The four subordinate executors, loaded held and released together after
/// RISCV B has invalidated every instruction cache.
#[cfg(feature = "firmware")]
pub const EXEC_SUBORDINATES: [Image; 4] = [
    EXEC_ROLES[0],
    EXEC_ROLES[1],
    EXEC_ROLES[2],
    (
        Core::NC,
        EXEC_NC,
        tt_isa::arch::blackhole::dm::nc::IMAGE_BASE,
    ),
];

/// RISCV NC's mover image (`tt_isa::arch::blackhole::dm::nc`), reached through the stub at NC's
/// reset PC.
#[cfg(feature = "firmware")]
pub const DM_NC: &[u8] = include_bytes!(env!("FIRMWARE_DM_NC"));

/// RISCV B's data mover (`tt_isa::arch::blackhole::dm`), loaded at [`tt_isa::arch::blackhole::dm::IMAGE_BASE`]
/// and reached through the jump the loader writes at its hardwired reset PC.
#[cfg(feature = "firmware")]
pub const DM_B: &[u8] = include_bytes!(env!("FIRMWARE_DM_B"));

/// Every image this build produced, by name, with its load address.
///
/// The list exists so a test can name every image the build gate judged, rather
/// than trusting that the one it embeds was among them.
#[cfg(all(test, feature = "firmware"))]
pub fn all_images() -> Vec<(&'static str, &'static [u8])> {
    vec![
        ("exec_b", EXEC_B),
        ("exec_t0", EXEC_ROLES[0].1),
        ("exec_t1", EXEC_ROLES[1].1),
        ("exec_t2", EXEC_ROLES[2].1),
        ("exec_nc", EXEC_NC),
        ("dm_nc", DM_NC),
        ("dm_b", DM_B),
        ("role_t0", ROLES[0].1),
        ("role_t1", ROLES[1].1),
        ("role_t2", ROLES[2].1),
    ]
}

/// FNV-1a over words: enough to skip rewriting an unchanged program or setup,
/// not a correctness check on the words.
pub(crate) fn hash_words(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, word| {
        (h ^ u64::from(*word)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The five executor images, staged once on one tile and copied to the rest
/// over the NoC.
///
/// The host writes them only where [`ImageCopy::source`] names: every other
/// tile of the grid receives the bytes from the dispatcher's B before its cores
/// are released (`firmware/src/dispatch.rs`, `replicate_images`). This is
/// tt-metal's install, where the dispatcher core writes each worker's kernel
/// binary and a write barrier precedes the go signal
/// (`tt_metal/impl/program/dispatch.cpp:1708-1785`, `cq_dispatch.cpp:857-960`,
/// `dispatch.cpp:2414-2417`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ImageCopy {
    /// Where the host wrote the bytes; its B does the copying.
    pub source: Option<NocCoord>,
    /// Every other tile of the grid, which must not have them host-written.
    pub workers: Vec<NocCoord>,
    /// The workers as maximal rectangles, `[x_start, y_start, x_end, y_end]`,
    /// so one image travels as one multicast per rectangle (a one-tile
    /// rectangle is a unicast, as tt-metal sends a single-core kernel group).
    pub rects: Vec<[u8; 4]>,
}

/// The image plan lives in B's dump block at the firmware's `SCRATCH_AT`,
/// which a launch only uses for its fan-out scratch after this copy is done.
/// See `firmware/src/dispatch.rs`; the constants there and here must agree.
const IMAGE_PLAN_AT: u32 = 24;
/// The word B publishes once every image write is acknowledged.
const IMAGE_READY_AT: u32 = 255;
/// The plan's first word; the firmware's `REPLICATE_MAGIC`.
const IMAGE_PLAN_MAGIC: u32 = 0x494D_4701;
/// What B leaves at [`IMAGE_READY_AT`]; the firmware's `IMAGES_READY_MAGIC`.
const IMAGE_READY_MAGIC: u32 = 0x5245_4144;

/// Word `k` of B's dump block.
fn dump_word(k: u32) -> u64 {
    mailbox::launch::Mailbox::b().dump_offset(k / 16, k % 16)
}

/// Word `k` of the image plan, in B's dump block at the firmware's
/// `SCRATCH_AT` (24), not at the block's first word: the descriptor is 0..23.
fn image_plan_at(k: u32) -> u64 {
    dump_word(IMAGE_PLAN_AT + k)
}

/// The word B publishes its completion in.
fn image_ready_at() -> u64 {
    dump_word(IMAGE_READY_AT)
}

/// The five executor images, as `(L1 address, bytes)`, in the order the host
/// loads them. Every tile's copy is identical and at the same address, so the
/// dispatcher's source address is also the worker's destination.
#[cfg(feature = "firmware")]
fn executor_images() -> [(u32, u32); 5] {
    use tt_isa::arch::blackhole::l1::roles;
    [
        (
            tt_isa::arch::blackhole::dm::IMAGE_BASE as u32,
            EXEC_B.len() as u32,
        ),
        (roles::BASE[0] as u32, EXEC_ROLES[0].1.len() as u32),
        (roles::BASE[1] as u32, EXEC_ROLES[1].1.len() as u32),
        (roles::BASE[2] as u32, EXEC_ROLES[2].1.len() as u32),
        (
            tt_isa::arch::blackhole::dm::nc::IMAGE_BASE as u32,
            EXEC_NC.len() as u32,
        ),
    ]
}

/// Partition `workers` into maximal rectangles of contiguous tiles, rows
/// merged while the same column run continues. A one-tile rectangle is a
/// unicast; a larger one is one multicast, exactly the split tt-metal makes
/// for a kernel group's core ranges (`ProgramBinaryCommandGenerator`,
/// `tt_metal/impl/program/dispatch.cpp:1735-1785`).
///
/// Unconditional: both the image copy and the launch fan-out use it.
pub(crate) fn worker_rectangles(workers: &[NocCoord]) -> Vec<[u8; 4]> {
    use std::collections::BTreeMap;
    let mut rows: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for w in workers {
        rows.entry(w.y()).or_default().push(w.x());
    }
    let mut rects: Vec<[u8; 4]> = Vec::new();
    // Rectangles open at the previous row, `[x_start, y_start, x_end, y_end]`.
    let mut open: Vec<[u8; 4]> = Vec::new();
    let mut previous_y: Option<u8> = None;
    for (y, xs) in rows.iter_mut() {
        xs.sort_unstable();
        xs.dedup();
        let Some(&first) = xs.first() else {
            continue;
        };
        let mut runs: Vec<(u8, u8)> = Vec::new();
        let (mut start, mut last) = (first, first);
        for &x in &xs[1..] {
            if x != last + 1 {
                runs.push((start, last));
                start = x;
            }
            last = x;
        }
        runs.push((start, last));
        let contiguous = previous_y.and_then(|p| p.checked_add(1)) == Some(*y);
        let mut used = vec![false; open.len()];
        let mut next: Vec<[u8; 4]> = Vec::new();
        for (x0, x1) in runs {
            let merged = if contiguous {
                open.iter().enumerate().find_map(|(i, rect)| {
                    (!used[i] && rect[0] == x0 && rect[2] == x1).then(|| {
                        used[i] = true;
                        [rect[0], rect[1], rect[2], *y]
                    })
                })
            } else {
                None
            };
            next.push(merged.unwrap_or([x0, *y, x1, *y]));
        }
        for (i, rect) in open.iter().enumerate() {
            if !used[i] {
                rects.push(*rect);
            }
        }
        open = next;
        previous_y = Some(*y);
    }
    rects.extend(open);
    rects
}

/// The command ring physically staged on a dispatcher tile: where its slot 0
/// is, how many slots it has, and the grid whose descriptor is staged beside
/// it. A module switch is refused while a slot is outstanding because the ring
/// and the descriptor belong to the module that installed them
/// (`runtime::run_begin`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Ring {
    /// The tile whose B consumes the ring.
    pub dispatcher: NocCoord,
    /// L1 address of slot 0's reader array.
    pub base: u32,
    /// Slots in the ring.
    pub depth: u32,
    /// Bytes per slot.
    pub stride: u32,
    /// Words in one argument array of the slots (the capacity every slot has).
    pub args_words: u32,
    /// Words in one argument array of the module that installed the ring. The
    /// slot's tag and generation sit after that module's two arrays, so its
    /// queued slots are read at its record's offsets, not the ring's width.
    pub record_words: u32,
    /// The part of the descriptor and of the L1 tables that a cached launch
    /// does not restage: argument width, writer offset, CB plan, interface
    /// table, setup program and program lengths. A reused ring may carry only
    /// a module with the same value; anything else reinstalls.
    pub descriptor: u64,
    /// The grid the descriptor's worker lists were staged for.
    pub grid: [u32; 2],
    /// The module whose L1 tables (mcast sites, coordinate table) this
    /// installation staged. Those tables are host-written once and live
    /// outside the DRAM program record, so a ring may carry a module that has
    /// them only if the module is the one that staged them.
    pub module: u64,
}

/// The next launch generation from the counter `seq`.
///
/// Every generation the host issues stays **below** [`SETUP_GENERATION`]: the
/// firmware starts the setup role with `generation | SETUP_GENERATION` so that
/// the value differs from the role generation that follows
/// (`firmware/src/dispatch.rs:109-112`, "the host keeps its generations below
/// the bit"). A generation at or above the bit makes the two runs one and the
/// same — `generation | bit == generation` — so the role thread never sees a new
/// value after the setup run, its role body does not run, and the tile stalls
/// with the unpack thread "done" and the reader blocked on a page nothing
/// consumes. Measured on the card: four wedges, every one with a
/// generation above the bit (`0xFFE403B8`, `0xFE63E2E4` in the markers), every
/// passing run with one below it.
fn next_generation_from(seq: u32) -> u32 {
    let next = seq.wrapping_add(1).max(1);
    if next >= SETUP_GENERATION { 1 } else { next }
}

/// The counter a leftover done word `seen` may raise: only a word **below**
/// [`SETUP_GENERATION`] can be a generation this driver ever issued, so only
/// such a word is adopted.
///
/// A leftover at or above the bit is instruction or data bytes that happen to
/// sit in a ring's done words; adopting it — which this once did — put the
/// process's generations above the bit as well, and the host cannot collide with
/// a value it never issues, so ignoring it loses nothing.
fn seed_floor(seq: u32, seen: u32) -> u32 {
    if seen < SETUP_GENERATION {
        seq.max(seen)
    } else {
        seq
    }
}

/// The bit the firmware ORs into the setup run's generation
/// (`firmware/src/dispatch.rs::SETUP_GENERATION`, which carries the same value):
/// every generation the host issues must stay below it.
pub const SETUP_GENERATION: u32 = 0x8000_0000;

/// What an installation left in L1 on every tile of its grid
/// ([`Device::note_staging`]): where a bulk host transfer may stage, and the
/// bytes the module itself owns.
///
/// The base is the module's own plan end (`Module::staging_at`), so a transfer
/// that honours it cannot reach the module's bytes. The record exists because
/// the *base* is only as good as the module it was derived from: the record is
/// refreshed by every installation (a ring reuse included), and
/// [`crate::host_dma`] refuses a transfer whose base is below `plan_end` rather
/// than run it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StagedModule {
    /// The first byte a bulk host transfer may occupy on a tile
    /// (`Module::staging_at`), and the bytes free above it.
    pub staging_at: u64,
    pub staging_bytes: u64,
    /// The module's own bytes on every tile of its grid,
    /// `[program_end, plan_end)`: programs, cbs, the live CB interface table,
    /// its pristine copy, the multicast sites and the L1-semaphore l1_semaphore.
    /// `plan_end` is `staging_at` before its alignment.
    pub program_end: u64,
    pub plan_end: u64,
    /// The module the record describes (`Module::hash`).
    pub module: u64,
}

/// One launched generation, kept in process-wide order so a stall can name the
/// kernel it was waiting on instead of only the tile
/// ([`note_launch`], [`launch_trail`]).
#[derive(Clone, Copy, Debug)]
pub struct LaunchRecord {
    /// Host-side launch number, counted from the process's first launch.
    pub seq: u64,
    /// The module's hash (`Module::hash`).
    pub module: u64,
    /// The grid the launch fanned out over.
    pub grid: [u32; 2],
    /// The tile whose B consumes the launch (the dispatcher, or the tile the
    /// host started directly on the non-dispatch path).
    pub tile: (u8, u8),
    /// The ring slot, or `u32::MAX` for a launch the host started per tile.
    pub slot: u32,
    /// The generation this launch carries.
    pub generation: u32,
    /// Whether the ring was reused (the module was not restaged).
    pub reuse: bool,
}

/// The launch trail: the last [`LAUNCH_TRAIL`] launches, oldest first.
static TRAIL: std::sync::Mutex<Vec<LaunchRecord>> = std::sync::Mutex::new(Vec::new());
static LAUNCH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many launches the trail keeps: enough to cover a ring's depth and the
/// few launches around it.
pub const TRAIL_LEN: usize = 24;

/// Record one launch, returning its sequence number. One lock and a push per
/// launch: the launch path already does device I/O, and this is what makes a
/// stall name its kernel.
pub fn note_launch(mut record: LaunchRecord) -> u64 {
    record.seq = LAUNCH_SEQ.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut trail) = TRAIL.lock() {
        if trail.len() == TRAIL_LEN {
            trail.remove(0);
        }
        trail.push(record);
    }
    if std::env::var_os("SKAM_LOG_LAUNCH_TRAIL").is_some() {
        eprintln!(
            "libskamandros: launch #{} module {:#x} grid {}x{} tile ({}, {}) slot {} generation {} reuse {}",
            record.seq,
            record.module,
            record.grid[0],
            record.grid[1],
            record.tile.0,
            record.tile.1,
            record.slot,
            record.generation,
            record.reuse,
        );
    }
    record.seq
}

/// The launches the process has issued, oldest first (at most
/// [`LAUNCH_TRAIL`]).
pub fn launch_trail() -> Vec<LaunchRecord> {
    TRAIL.lock().map(|trail| trail.clone()).unwrap_or_default()
}

/// One unfinished launch's written DRAM buffers: the addresses its parameters
/// name that the program writes, the cell that reports its completion, and the
/// module it launched (for the message). A later launch that writes one of
/// these addresses waits here first (tt-metal's first-write stall,
/// `impl/buffers/dispatch.cpp:83-84`, `:730-751`).
struct OutstandingWrites {
    addresses: Vec<u64>,
    pending: crate::runtime::Pending,
    module: u64,
}

/// Process-wide ownership of one chip's power state.
///
/// `AICLK_GO_BUSY`/`GO_LONG_IDLE` are chip-wide ARC state with no reference
/// count: if two handles -- in this process or another -- hold the same chip,
/// the first to drop idles it under the other, which then computes at the
/// operating point where the Matrix Unit's `Src` reads are unreliable
/// (metalium-rs `device.rs`, `Drop for Device`). The card's cross-process claim
/// is tt-kmd's session lock (`Kmd::open`); this is the process-local half, so a
/// second handle fails loudly instead of silently sharing the power state. The
/// claim is released when the surviving [`Device`] is dropped.
static CHIP_OWNER: AtomicBool = AtomicBool::new(false);

struct ChipClaim;

impl ChipClaim {
    fn acquire(chip: &str) -> Result<ChipClaim, ttStatus> {
        if CHIP_OWNER
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: {chip} is already open in this process; a second handle \
                 would return the chip to its idle operating point under the first (one holder per chip)"
            );
            return Err(status);
        }
        Ok(ChipClaim)
    }
}

impl Drop for ChipClaim {
    fn drop(&mut self) {
        CHIP_OWNER.store(false, Ordering::Release);
    }
}

/// One Tenstorrent chip, reached through a TLB window.
///
/// The transport is one field: [`Link::Sim`] is the `dlopen`ed simulator, and
/// [`Link::Driver`] is `/dev/tenstorrent/N`. The architecture is another
/// (`arch`), chosen at open from the identity the target reports; everything
/// else here is device state, discovered through the same window.
pub struct Device {
    link: Link,
    /// Which chip this is. Chosen by [`Device::open`] from the identity the
    /// target reports, never assumed.
    arch: Architecture,
    /// The configuration the main TLB window is known to hold. The registers
    /// are write-only, so this is the only record of the current mapping.
    ///
    /// The poll window has its own record below: the launch writes through the
    /// main window and polls through the poll window, and one shared record
    /// would be clobbered by the alternation, reconfiguring both every launch.
    /// The DMA window shares this record, as it did before the poll window
    /// existed; a DMA transfer is not on the launch path.
    shadow: Option<(u16, [u32; 3])>,
    /// The configuration the poll window is known to hold; see [`Device::shadow`].
    poll_shadow: Option<(u16, [u32; 3])>,
    /// The tile the low-level L1 accessors currently target. Everything is
    /// per tile, so a caller selects one before a per-tile step.
    tile: NocCoord,
    /// Every Tensix tile the part has, in row-major order (logical order). A
    /// module's `(x, y)` is an index into this.
    tiles: Vec<NocCoord>,
    /// Tensix columns in [`Device::tiles`]: the width of the logical grid.
    columns: usize,
    /// DRAM channels that can hold data, once the architecture's DRAM model is
    /// known. `None` until the bring-up fills it.
    dram: Option<DramModel>,
    /// First byte of each channel this device has not handed out, in logical
    /// channel order.
    dram_used: Vec<u64>,
    /// Freed single-channel DRAM extents, `(first byte, length)`, in the same
    /// order as [`Device::dram_used`]. A striped allocation's base is the
    /// highest cursor, and every channel's gap up to it is returned here, so a
    /// single-channel allocation still uses it. [`Device::free_tensor`] does
    /// not add to these: a striped tensor's one uniform extent goes to
    /// [`Device::striped_free`]. The cursors never rewind, so an extent is the
    /// only form a freed byte takes.
    dram_free: Vec<Vec<(u64, u64)>>,
    /// Freed striped extents, `(base, length)`: one base and one length valid
    /// in every channel, the shape [`Device::alloc_interleaved`] reserves and
    /// [`Device::free_tensor`] returns. They are kept apart from the
    /// per-channel lists because only a channel-uniform extent can hold a
    /// striped tensor; a single channel's free range cannot.
    striped_free: Vec<(u64, u64)>,
    /// The pinned host buffer the PCIe DMA engine reads, once a bulk transfer
    /// has needed one. `None` on the simulator, whose transfers go through the
    /// window like a register access.
    dma: Option<crate::kmd::DmaBuffer>,
    /// Tensors whose pages are striped across the channels, in allocation
    /// order. A tagged address names one of these.
    interleaved: Vec<Interleaved>,
    /// Is `exec_b` resident and looping on the tile?
    exec_started: HashSet<NocCoord>,
    /// Where the executor images stand and which tiles are to receive them
    /// over the NoC (`ImageCopy`). Set by `runtime::run_begin` for a full
    /// installation and consumed tile by tile by `start_executors`.
    images: Option<ImageCopy>,
    /// The last generation handed to any core. Device-wide, so a value a core
    /// has run never repeats: the setup program and the launch that follows it
    /// are two different generations even though they are the first two runs.
    launch_seq: u32,
    /// The next ring slot a launch of the installed module fills
    /// (`runtime::dispatch_launch`): `slot = ring_head % depth`.
    ring_head: u32,
    /// The grid whose worker list and fan-out rectangles this dispatcher's L1
    /// already holds, so a later launch of the same grid writes none of them.
    /// Cleared by a new installation, whose staging overwrites the region.
    root_plan: Option<[u32; 2]>,
    /// The generation last written into each ring slot, and the last one the
    /// host saw acknowledged (0 = none). A slot whose two words agree was
    /// filled and waited for, so it is reusable without a device read; a slot
    /// still in flight is waited for by its known generation. This replaces
    /// the two reads (generation and done) that every wrapped launch used to
    /// pay, which cost more than the launch's whole payload.
    ring_filled: Vec<u32>,
    ring_acked: Vec<u32>,
    /// Programs already placed at their L1 address: `(tile, address, words,
    /// hash)`. The program cache is per tile, and a launch only names the
    /// address; an identical program on the same tile is not rewritten.
    placed: Vec<(NocCoord, u32, u64, u64)>,
    /// Host-staged words already at their tile address, keyed by
    /// `(tile x, tile y, address)`. A launch compares what it would write with
    /// this and writes only the runs that differ, so a repeated launch has no
    /// argument traffic at all and a first launch writes each block once.
    staged: std::collections::HashMap<(u8, u8, u64), Vec<u32>>,
    /// The value the next `l1_barrier` writes. Alternating means the word can
    /// never already hold the value being written, so one write and one
    /// read-back prove the write landed (tt-metal's two-phase
    /// `insert_host_to_device_barrier` is this written out without knowing the
    /// previous value).
    barrier_flag: u32,
    /// The command ring staged on the dispatcher tile, if one is. A module
    /// switch that needs the full path is refused while a slot in this ring is
    /// still outstanding: the ring belongs to the module that installed it, and
    /// overwriting it would drop a queued launch.
    installed_ring: Option<Ring>,
    /// Tiles whose Tensix backend has been released from soft reset. Releasing
    /// is idempotent, and the register read it costs is per launch otherwise.
    backend_released: Vec<NocCoord>,
    /// Tiles whose dispatcher descriptor, core info and launch messages are
    /// the unified, grid-independent form: the tile reports to the grid's root
    /// and fans no one out. Such a tile is staged once, when its executors are
    /// first booted, and a launch of any grid over it then costs no host store
    /// of its own. A path that stages a different descriptor shape (a
    /// non-dispatchable launch, or a ring replacement that clears the
    /// descriptors) clears this.
    configured: HashSet<NocCoord>,
    /// The grid-dependent part of a launch's plan: every worker's packed NoC
    /// endpoint and the fan-out rectangles. Both are a function of the grid
    /// alone, so a repeated grid (the steady state of a benchmark) reuses
    /// them instead of rebuilding the list and calling `worker_rectangles`
    /// every launch.
    grid_plan: Option<([u32; 2], Vec<u32>, Vec<u32>)>,
    /// The last composed launch record: the module, parameters, grid and
    /// dispatcher tile it was built for, and the bytes the window write sends,
    /// with a zero generation. A record is the same bytes every launch -- the
    /// dispatcher patches each worker's own coordinate, and the generation is
    /// patched in per launch -- so only the first launch of a (module, params,
    /// grid, tile) composes it.
    slot_image: Option<(u64, Vec<u64>, [u32; 2], (u8, u8), Vec<u8>)>,
    /// Has the host written DRAM since the last barrier? A launch only needs
    /// the DRAM barrier if it has: the barrier exists to make posted host
    /// writes visible to the device, and a launch after no host write has
    /// nothing to flush.
    dram_dirty: bool,
    /// The module whose programs, arguments, CB interface template and
    /// dispatcher descriptor are staged on every tile of its grid
    /// (`Module::hash` with the resolved grid). A launch of that same module
    /// again can be fanned out on the card from one tile instead of staged from
    /// the host. Cleared whenever the tiles are reset or their executors
    /// restart.
    installed: Option<u64>,
    /// The host-DMA staging region `(first byte, bytes)` on the transfer tile:
    /// the installed module's own
    /// ([`crate::module::Module::staging_at`]), recorded by every install.
    /// `None` until a module has been staged, and again after the tile's L1 is
    /// reset (`Device::staging_region` then answers with the whole arena, which
    /// nothing has planned). A download that ignored it would stage its chunk
    /// on the module's cbs and interface tables.
    module_plan: Option<StagedModule>,
    /// The CB interface table's L1 address, from the launch's arguments, so a
    /// timed-out launch can say which buffer each role is waiting on.
    iface_at: u32,
    /// The multicast site block's L1 address, so a timed-out launch can print
    /// the protocol words (arrival, credit, done, trip) each core is stopped on.
    site_at: u32,
    /// How many sites that block holds: one per expanded cb pair.
    site_count: u32,
    /// The tile's data movers, once a bulk host transfer has started them.
    /// `None` until then, and always on the simulator, which serves no host
    /// DMA.
    pub(crate) movers: Option<crate::host_dma::Movers>,
    /// Every module's DRAM program record (`crate::program_cache`). Written
    /// once per module; a launch names the record instead of staging programs.
    pub(crate) program_cache: crate::program_cache::ProgramCache,
    /// Host bytes written into a tile's L1 since this device opened, and into
    /// DRAM. The first is the launch cost the program cache is measured by;
    /// the second says what one module's record cost. Both count only writes
    /// the host path issues through this driver.
    host_l1_bytes: u64,
    host_dram_bytes: u64,
    /// Launches that are still outstanding, with the DRAM parameters they
    /// write. A new launch that writes one of those addresses waits for the
    /// older launch before it stages anything (check 6: a per-launch check
    /// cannot see two launches racing the same answer buffer).
    outstanding_writes: Vec<OutstandingWrites>,
    /// A `TT_ERROR_FIRMWARE_TIMEOUT` leaves a stranded tile: every later
    /// launch, install or copy is refused with [`ttStatus::TT_ERROR_DEVICE_WEDGED`]
    /// until the device is closed and opened again (`ttInit`'s reopen), which
    /// is exactly the reset-then-reopen a person performs. Cleared only by
    /// [`Device::new`], never by [`Device::quiesce`] or `ttRelease`.
    wedged: bool,
    /// Did [`Device::open`] raise the chip to its busy operating point? If so,
    /// dropping the device returns it to idle. The flag is cleared by an
    /// explicit idle, so `ttRelease`'s own idle and the drop do not send the
    /// message twice.
    busy: bool,
    /// This process's single holder of the chip's power state. Dropped with the
    /// device, which is what lets a later `open` claim the chip again.
    _claim: ChipClaim,
    /// The card session this handle opened (`card.session`), removed when the
    /// handle drops unless a stall sealed it. `None` on the simulator, which
    /// writes no card state.
    session: Option<crate::card_state::Session>,
}

/// Return the chip to its idle operating point if [`Device::open`] raised it.
///
/// **The chip power state is held once.** Busy/idle is chip-wide ARC state with no reference
/// count: if two handles hold the same chip, the first to drop idles it under
/// the other, which then computes where the Matrix Unit's `Src` reads are
/// unreliable (metalium-rs `device.rs`, `Drop for Device`). [`ChipClaim`] makes
/// the second handle impossible in this process, and tt-kmd's session lock
/// makes it impossible from another. A failure here can only be reported, not
/// returned; the worst case is a chip left busy, which is safe.
impl Drop for Device {
    fn drop(&mut self) {
        // A wedged device is not touched: the clock change would be a card
        // access the timeout latch exists to refuse (`runtime::release`'s
        // rule). A chip left busy is safe. The session file is kept as evidence
        // — a close after a stall is not a clean close — and the wedge marker
        // beside it names the wait.
        if self.wedged {
            if let Some(session) = &mut self.session {
                session.seal();
            }
            return;
        }
        if !self.busy {
            return;
        }
        if let Err(status) = self.set_power_state(false) {
            eprintln!(
                "libskamandros: {status}: could not return the chip to its idle operating point \
                 while dropping it; a chip left busy is safe"
            );
        }
    }
}

impl Device {
    /// The architecture this device was opened as.
    pub(crate) fn architecture(&self) -> Architecture {
        self.arch
    }

    /// Open whichever target is present.
    ///
    /// `$TT_METAL_SIMULATOR` names a simulator shared object and takes
    /// precedence, exactly as tt-metal's runtime chooses; without it the card
    /// is opened through tt-kmd. The architecture is then read from the target
    /// itself — configuration space in the simulator, `GET_DEVICE_INFO` on the
    /// card — and brought up as that chip.
    pub fn open() -> Result<Device, ttStatus> {
        match std::env::var_os(LIB_PATH_ENV).filter(|p| !p.is_empty()) {
            Some(_) => Self::open_simulator(),
            None => Self::open_hardware(),
        }
    }

    /// Open the device with `arch`'s shared state, before its own bring-up.
    ///
    /// Nothing architecture-specific belongs here: `tiles`, `columns` and
    /// `dram` are empty until the bring-up fills them, and every accessor that
    /// needs one refuses until it is set.
    fn new(link: Link, arch: Architecture, claim: ChipClaim) -> Device {
        Device {
            link,
            arch,
            shadow: None,
            poll_shadow: None,
            tile: NocCoord::new(0, 0).expect("(0, 0) is a NoC coordinate"),
            tiles: Vec::new(),
            columns: 0,
            dram: None,
            dram_used: Vec::new(),
            dram_free: Vec::new(),
            striped_free: Vec::new(),
            dma: None,
            interleaved: Vec::new(),
            exec_started: HashSet::new(),
            images: None,
            launch_seq: 0,
            ring_head: 0,
            root_plan: None,
            ring_filled: Vec::new(),
            ring_acked: Vec::new(),
            placed: Vec::new(),
            staged: std::collections::HashMap::new(),
            barrier_flag: L1_BARRIER_SET,
            installed_ring: None,
            backend_released: Vec::new(),
            configured: HashSet::new(),
            grid_plan: None,
            slot_image: None,
            dram_dirty: false,
            installed: None,
            module_plan: None,
            iface_at: 0,
            site_at: 0,
            site_count: 0,
            movers: None,
            program_cache: crate::program_cache::ProgramCache::default(),
            host_l1_bytes: 0,
            host_dram_bytes: 0,
            outstanding_writes: Vec::new(),
            wedged: false,
            busy: false,
            _claim: claim,
            session: None,
        }
    }

    /// Load the simulator and open the chip it presents.
    fn open_simulator() -> Result<Device, ttStatus> {
        let claim = ChipClaim::acquire("chip 0 (simulator)")?;
        let path = std::env::var_os(LIB_PATH_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("libttsim_bh.so"));
        let lib = Lib::open(path.as_os_str())?;

        // Chip 0 must answer configuration space. Only the simulator has a
        // configuration-space path: tt-kmd exposes no ioctl for it, and the
        // card's identity check is `GET_DEVICE_INFO` at open (`Kmd::open`).
        let id = lib.config_rd32(0, 0);
        if id == u32::MAX {
            let status = ttStatus::TT_ERROR_NO_DEVICE;
            eprintln!(
                "libskamandros: {status}: chip 0's configuration-space dword at offset 0 reads all-ones"
            );
            return Err(status);
        }
        let vendor = (id & 0xFFFF) as u16;
        let device = (id >> 16) as u16;
        if vendor != VENDOR_ID_TENSTORRENT {
            let status = ttStatus::TT_ERROR_NOT_BLACKHOLE;
            eprintln!(
                "libskamandros: {status}: chip 0 is {vendor:#06x}:{device:#06x}, not vendor {VENDOR_ID_TENSTORRENT:#06x}"
            );
            return Err(status);
        }
        // The device id is the whole architecture decision: it chooses both
        // the grid probe and every address the driver uses below the device.
        let Some(arch) = Architecture::from_device_id(device) else {
            let status = ttStatus::TT_ERROR_NOT_BLACKHOLE;
            eprintln!(
                "libskamandros: {status}: chip 0 is {vendor:#06x}:{device:#06x}, and device {device:#06x} is neither Blackhole's {DEVICE_ID_BLACKHOLE:#06x} nor Quasar's {DEVICE_ID_QUASAR:#06x}"
            );
            return Err(status);
        };

        let device = Device::new(Link::Sim(lib), arch, claim);
        match arch {
            Architecture::Blackhole => device.bring_up_blackhole(),
            Architecture::Quasar => device.bring_up_quasar(),
        }
    }

    /// Point every channel cursor at [`DRAM_FIRST`] with no freed extents.
    /// Every bring-up runs this once its channel count is known, so the
    /// cursors and the free lists always have one entry per channel.
    fn reset_dram(&mut self, channels: usize) {
        self.dram_used = vec![DRAM_FIRST; channels];
        self.dram_free = vec![Vec::new(); channels];
        self.striped_free = Vec::new();
    }

    /// Discover a Blackhole's live grid and leave its cores held.
    ///
    /// The live Tensix grid comes from the ARC's telemetry, never from the
    /// part's population: ttsim v1.16 (and a harvested chip) refuses accesses
    /// to a fused-off tile's registers, and a guessed full grid writes exactly
    /// there.
    fn bring_up_blackhole(mut self) -> Result<Device, ttStatus> {
        self.tile = tt_isa::arch::blackhole::arc::arc_tile();
        self.dram = Some(DramModel::Blackhole(BlackholeDram::FULL));
        self.reset_dram(usize::from(BlackholeDram::FULL.channels().count()));

        // Before any tile is named: with translation off, a logical column number
        // is a physical one, and the first n of them are the wrong set.
        if !self.translation_enabled()? {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: the NIU is not translating coordinates; this driver addresses tensix tiles logically and would name a fused-off column"
            );
            return Err(status);
        }
        let tensix = self.probe_tensix()?;
        self.tiles = tensix.tiles().collect();
        self.columns = tensix.enabled_column_count();
        self.tile = *self.tiles.first().ok_or_else(|| {
            let status = ttStatus::TT_ERROR_NO_TENSIX_TILE;
            eprintln!(
                "libskamandros: {status}: the live grid names no Tensix tile, so there is none to \
                 select"
            );
            status
        })?;
        // A previous process (`ttRelease` only drops this struct) leaves its
        // cores running and its mailboxes written. Reopening is the 0 -> 1
        // transition, so it cannot disturb a live caller: hold the five cores
        // and clear the launch state here, making the next launch start from a
        // known tile.
        self.quiesce()?;
        Ok(self)
    }

    /// Name a Quasar's tiles and leave the rest of the device layer for later.
    ///
    /// Quasar has no ARC and no harvesting, so there is nothing to probe: its
    /// functional workers are the fixed table from
    /// `tt_isa::arch::quasar::noc::grid` (the descriptor's
    /// `functional_workers`), and its DRAM is the fixed two-channel table from
    /// `tt_isa::arch::quasar::dram`. Its harts are held and its launch words
    /// cleared, so a previous process's run cannot leak into this one.
    fn bring_up_quasar(mut self) -> Result<Device, ttStatus> {
        use tt_isa::arch::quasar::noc::grid;
        let (tiles, columns) = fixed_worker_grid(&grid::WORKERS);
        self.tiles = tiles;
        self.columns = columns;
        self.dram = Some(DramModel::Quasar(QuasarDram::FULL));
        self.reset_dram(usize::from(QuasarDram::FULL.channels().count()));
        self.tile = *self.tiles.first().ok_or_else(|| {
            let status = ttStatus::TT_ERROR_NO_TENSIX_TILE;
            eprintln!(
                "libskamandros: {status}: Quasar's fixed worker table lists no Tensix tile, so \
                 there is none to select"
            );
            status
        })?;
        self.quasar_quiesce()?;
        Ok(self)
    }

    /// Take the card through `/dev/tenstorrent/0`.
    ///
    /// The same `Device` as [`Device::open`], over the driver link: BAR0 mapped
    /// through tt-kmd, one window the driver arbitrated, and the card's telemetry
    /// consulted before any Tensix tile is named.
    ///
    /// Device 0 only: on a multi-card host the node is not chosen, so a second
    /// card is not reached. Opening the card also requires `TT_HARDWARE=1`, so
    /// nothing reaches silicon by accident, and `SKAM_CARD_WRAPPER=1`, which only
    /// `scripts/card_run.sh` sets: the wrapper is the floor (lock, marker check,
    /// `timeout 70`), and a raw `TT_HARDWARE=1 cargo test` cannot bypass it.
    ///
    /// Before either, the card's persistent state is consulted: a wedge marker or
    /// a session file left by a process that did not close the device refuses the
    /// open with [`ttStatus::TT_ERROR_DEVICE_WEDGED`], quoting the file, and no
    /// device access happens. A refusal is not a reset; only `skam card-clear`,
    /// after the board is reset, removes the markers.
    pub fn open_hardware() -> Result<Device, ttStatus> {
        let state = crate::card_state::State::resolve();
        state.refuse()?;
        if std::env::var_os("TT_HARDWARE").as_deref() != Some(OsStr::new("1")) {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: refusing to open the card: TT_HARDWARE=1 is required (and TT_METAL_SIMULATOR is unset)"
            );
            return Err(status);
        }
        if std::env::var_os(crate::card_state::WRAPPER_ENV).as_deref() != Some(OsStr::new("1")) {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: refusing to open the card outside the card wrapper: {} is unset. Every card run goes through `scripts/card_run.sh`, which takes the card lock, refuses a wedged marker, and bounds the run; a bare `TT_HARDWARE=1 cargo test` would skip all three",
                crate::card_state::WRAPPER_ENV
            );
            return Err(status);
        }
        // The session is written before the chip is claimed, and dropped (and so
        // removed) if any step below fails: a failed open is not a wedge.
        let session = state.begin_session()?;
        let claim = ChipClaim::acquire("chip 0 (/dev/tenstorrent/0)")?;
        let kmd = Kmd::open(0)?;
        // `Kmd::open` identifies a Blackhole and maps BAR0 with its geometry;
        // tt-kmd has no Quasar path this driver could use, so the card link is
        // Blackhole's by construction.
        let mut device = Device::new(Link::Driver(kmd), Architecture::Blackhole, claim);
        device.dram = Some(DramModel::Blackhole(BlackholeDram::FULL));
        device.reset_dram(usize::from(BlackholeDram::FULL.channels().count()));
        device.tile = tt_isa::arch::blackhole::arc::arc_tile();

        // The ARC publishes every address the rest of this reads, so it is
        // waited for first, as tt-metal waits before it creates its messenger or
        // its telemetry reader.
        device.wait_arc_ready()?;
        if !device.translation_enabled()? {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: the NIU is not translating coordinates; this driver addresses tensix tiles logically and would name a fused-off column"
            );
            return Err(status);
        }
        let tensix = device.probe_tensix()?;
        device.tiles = tensix.tiles().collect();
        device.columns = tensix.enabled_column_count();
        device.tile = *device.tiles.first().ok_or_else(|| {
            let status = ttStatus::TT_ERROR_NO_TENSIX_TILE;
            eprintln!(
                "libskamandros: {status}: the card's enabled Tensix grid names no tile, so there \
                 is none to select"
            );
            status
        })?;
        let dram = device.probe_dram()?;
        device.dram = Some(DramModel::Blackhole(dram));
        device.reset_dram(usize::from(dram.channels().count()));

        // Firmware trains each GDDR channel after power-up, and tt-metal waits
        // for every enabled channel before it touches DRAM (`LocalChip`'s
        // constructor -> `wait_chip_to_be_ready`, `local_chip.cpp:107-112`,
        // `chip.cpp:81-95`). The status is `GDDR_STATUS`'s two bits per channel
        // (`firmware_info_provider.cpp:470-488`). A channel that failed is
        // refused rather than retrained: tt-metal's recovery is
        // `TOGGLE_GDDR_RESET`, an ARC message that disturbs the card's DRAM, and
        // this driver sends no reset. tt-metal ends its wait when the tag is
        // absent, and so does this.
        let enabled = dram.enabled_mask();
        let started = std::time::Instant::now();
        loop {
            let Some(status) = device.arc_tag(tt_isa::arch::blackhole::arc::tag::GDDR_STATUS)?
            else {
                eprintln!(
                    "libskamandros: telemetry carries no GDDR training status; not waiting for \
                     training"
                );
                break;
            };
            let mut failed = None;
            let mut trained = true;
            for bank in 0..u32::from(tt_isa::arch::blackhole::dram::CHANNELS) {
                if enabled & (1 << bank) == 0 {
                    continue;
                }
                let state = (status >> (2 * bank)) & 0x3;
                if state == GDDR_TRAINED {
                    continue;
                }
                trained = false;
                if state & GDDR_FAILED != 0 {
                    failed = Some(bank);
                }
            }
            if let Some(bank) = failed {
                let refused = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {refused}: GDDR channel {bank} failed training (status word {status:#010x}); refusing to use DRAM, and not retraining it"
                );
                return Err(refused);
            }
            if trained {
                break;
            }
            if started.elapsed() >= DRAM_TRAINING_TIMEOUT {
                let refused = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {refused}: GDDR training still reads {status:#010x} after {DRAM_TRAINING_TIMEOUT:?}; refusing to use DRAM"
                );
                return Err(refused);
            }
        }

        // Nothing on the card is ours until now, and a previous process leaves
        // its cores running: hold the five on every tile, clear the launch state,
        // and register the one write that survives this process dying. The driver
        // performs that write when the descriptor closes, whatever closed it
        // (`tt_cdev_release_noc_cleanup`, `chardev.c:1021-1030`).
        device.quiesce()?;
        let held = soft_reset_mask(Core::B)
            | soft_reset_mask(Core::T0)
            | soft_reset_mask(Core::T1)
            | soft_reset_mask(Core::T2)
            | soft_reset_mask(Core::NC);
        let first = device.tile;
        if let Link::Driver(kmd) = &device.link {
            kmd.hold_on_close(first.x(), first.y(), soft_reset_register(), held)?;
        }
        // tt-metal puts the chip at its busy operating point once the device is
        // up (`Cluster::deassert_resets_and_set_power_state`, `cluster.cpp:1080-1099`).
        // At the idle point the Matrix Unit's `Src` reads are unreliable on
        // silicon, so this belongs to bringing the device up.
        device.set_power_state(true)?;
        // Which target this is: the same C ABI drives ttsim, which prints
        // nothing, so this line is what tells a run it reached silicon.
        let clock = device
            .arc_tag(tt_isa::arch::blackhole::arc::tag::AICLK)?
            .map_or_else(|| "unknown".to_string(), |mhz| format!("{mhz} MHz"));
        let limit = device
            .arc_tag(tt_isa::arch::blackhole::arc::tag::AICLK_LIMIT_MAX)?
            .map_or_else(|| "unknown".to_string(), |mhz| format!("{mhz} MHz"));
        eprintln!(
            "libskamandros: running on hardware: {}/{}, {} Tensix columns, {} tiles, \
             DRAM mask {:#04x}, AICLK {clock} (limit {limit})",
            crate::kmd::DEV_DIR,
            0,
            device.columns,
            device.tiles.len(),
            dram.enabled_mask(),
        );
        device.session = Some(session);
        Ok(device)
    }

    /// Wait for the ARC to report that it is up, before anything reads its
    /// memory.
    ///
    /// tt-metal's device init reads one scratch word (`probe_arc`) and then
    /// waits here *before* it creates either its message queue or its telemetry
    /// reader (`TTDevice::init_tt_device`, `tt_device.cpp:119-123`):
    /// `BlackholeTTDevice::wait_arc_core_start` polls `SCRATCH_RAM_2` until its
    /// low three bits read `0x5` (`blackhole_tt_device.cpp:182-203`). Everything
    /// this driver learns about the chip — the harvesting masks, the DRAM mask,
    /// the clock — is read from addresses the ARC publishes, so the same wait
    /// belongs before the first of those reads.
    ///
    /// All ones is the NoC not answering, the state tt-kmd turns into `-EIO`
    /// (`blackhole.c:543-545`); it is reported rather than polled.
    fn wait_arc_ready(&mut self) -> Result<(), ttStatus> {
        use tt_isa::arch::blackhole::arc;
        let arc_tile = arc::arc_tile();
        let started = std::time::Instant::now();
        loop {
            let status = self.arc_word(arc_tile, arc::BOOT_STATUS)?;
            if status == u32::MAX {
                let refused = ttStatus::TT_ERROR_DEVICE;
                eprintln!(
                    "libskamandros: {refused}: the ARC's boot-status word at {:#x} did not answer; the NoC is not routing to the ARC tile",
                    arc::BOOT_STATUS
                );
                return Err(refused);
            }
            if status & 0x7 == arc::BOOT_STATUS_READY {
                return Ok(());
            }
            if started.elapsed() >= ARC_READY_TIMEOUT {
                let refused = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {refused}: the ARC's boot status still reads {status:#010x} after {ARC_READY_TIMEOUT:?}; refusing to read its memory"
                );
                return Err(refused);
            }
            std::thread::sleep(ARC_READY_POLL);
        }
    }

    /// Does the NIU translate coordinates?
    ///
    /// Every Tensix tile this driver names is a *logical* coordinate: with
    /// translation on, the NIU maps it onto a surviving physical column, which is
    /// why the first `n` columns of the grid are the right ones on a harvested chip
    /// ([`tt_isa::arch::blackhole::noc::grid::Tensix`]). With translation off those numbers are
    /// physical and the first `n` are the wrong set — a write to a fused-off tile,
    /// which is a hung NoC.
    ///
    /// tt-metal reads the same bit before building any coordinate
    /// (`BlackholeTTDevice::get_noc_translation_enabled`, `blackhole_tt_device.cpp:123-135`):
    /// BAR0 at the PCIe NIU's configuration register, bit 14. ttsim decodes the same
    /// BAR0 window (`PCIE_NIU0_BASE 0x1FD04000`) and reports the bit set, so this is
    /// checked on both targets rather than assumed.
    fn translation_enabled(&mut self) -> Result<bool, ttStatus> {
        let mut word = [0u8; 4];
        self.link.mem_read(BAR0_BASE + NIU_CFG_0, &mut word);
        let cfg = u32::from_le_bytes(word);
        // A read the NoC did not answer comes back all ones, whose bit 14 is
        // set: reading that as "translation is on" would be a sentinel mistaken
        // for an answer, and every tile named afterwards would be a guess.
        if cfg == u32::MAX {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {status}: the PCIe NIU's configuration register at 0x{NIU_CFG_0:08X} did not answer; refusing to name any tile"
            );
            return Err(status);
        }
        Ok((cfg >> 14) & 1 != 0)
    }

    /// Which GDDR channels can hold data, from the ARC's telemetry.
    ///
    /// tt-metal reads `ENABLED_GDDR` and inverts it to obtain the *harvested*
    /// mask (`BlackholeTTDevice::get_chip_info`,
    /// `blackhole_tt_device.cpp:146-149`, `~read_entry & 0xFF`); the driver's own
    /// sysfs cannot answer it, because `tt_telemetry_probe` caches only the tags
    /// that back an attribute. The tag itself is the enabled mask, so this walk
    /// must not invert it again.
    fn probe_dram(&mut self) -> Result<BlackholeDram, ttStatus> {
        use tt_isa::arch::blackhole::arc;
        let arc_tile = arc::arc_tile();
        let table = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_PTR)?);
        let values = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_DATA)?);
        if !arc::is_within_csm(table, 8) || !arc::is_within_csm(values, 4) {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: the ARC's telemetry table pointer {table:#x} (8 bytes) or value pointer {values:#x} (4 bytes) is outside its CSM"
            );
            return Err(status);
        }
        let version = self.arc_word(arc_tile, table)?;
        let entries = self.arc_word(arc_tile, table + 4)?;
        let tag_table = 8 + 4 * u64::from(entries);
        // The header word is `major << 16 | minor << 8 | patch`, so the major
        // version is its top byte, exactly as the driver reads it
        // (`blackhole.c:485-497`). Comparing the whole word would refuse every
        // firmware whose version is not literally 1.
        if ((version >> 16) & 0xFF) > arc::TELEMETRY_MAX_MAJOR_VERSION
            || entries > arc::TELEMETRY_MAX_ENTRIES
            || !arc::is_within_csm(table, tag_table)
        {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: the ARC's telemetry header {version:#010x} names major {} (at most {}), {entries} entries (at most {}) and a {tag_table} byte table, which the CSM at {table:#x} cannot hold",
                (version >> 16) & 0xFF,
                arc::TELEMETRY_MAX_MAJOR_VERSION,
                arc::TELEMETRY_MAX_ENTRIES
            );
            return Err(status);
        }
        let mut enabled = None;
        for i in 0..u64::from(entries) {
            let entry = self.arc_word(arc_tile, table + 8 + 4 * i)?;
            if entry & 0xFFFF != u32::from(arc::tag::ENABLED_GDDR) {
                continue;
            }
            let at = values + 4 * u64::from(entry >> 16);
            if !arc::is_within_csm(at, 4) {
                let status = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {status}: the ENABLED_GDDR value at {at:#x} (entry {entry:#010x} of the table at {table:#x}) is outside the ARC's CSM"
                );
                return Err(status);
            }
            enabled = Some(self.arc_word(arc_tile, at)?);
        }
        // An absent tag names nothing, and guessing a full part from firmware
        // that does not publish it is the mistake this walk exists to avoid. The
        // word is the *enabled* mask, which is the shape `Dram` is built from;
        // tt-metal's inversion to a harvested mask
        // (`blackhole_tt_device.cpp:146-149`) is its own bookkeeping, not this
        // one's.
        let mask = enabled.ok_or_else(|| {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!("libskamandros: {status}: none of the ARC's {entries} telemetry entries carries tag ENABLED_GDDR");
            status
        })?;
        BlackholeDram::from_enabled_mask(mask as u8).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!("libskamandros: {status}: the ENABLED_GDDR mask {mask:#010x} names no channel Blackhole's DRAM table has");
            status
        })
    }

    /// This chip's live Tensix columns, from the ARC's telemetry table.
    ///
    /// tt-metal's `ArcTelemetryReader` (`umd/device/arc/arc_telemetry_reader.cpp`)
    /// takes the table and value pointers from the ARC's reset-unit scratch, then
    /// the entry count and the tag table from the table, whose words are
    /// `tag | offset << 16` and whose values live in the value block at that
    /// offset. The tag this driver needs is `ENABLED_TENSIX_COL`, whose bits
    /// index the harvesting order rather than physical columns. It is read the
    /// way tt-metal reads it ([`tt_isa::arch::blackhole::noc::grid::Tensix::from_enabled_column_mask`]),
    /// and the survivors are a prefix of the translated columns whatever the bit
    /// order (`NoC/Coordinates.md:54`). A chip that will not name its columns,
    /// or names none at all, is refused: assuming a full part writes to a
    /// fused-off tile, which ttsim v1.16 treats as undefined.
    fn probe_tensix(&mut self) -> Result<tt_isa::arch::blackhole::noc::grid::Tensix, ttStatus> {
        use tt_isa::arch::blackhole::arc;
        let arc_tile = arc::arc_tile();
        let table = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_PTR)?);
        let values = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_DATA)?);
        // The pointers come from firmware: a CSM read is a NoC read, and an
        // address outside the CSM is an unmapped ARC read, which hangs.
        if !arc::is_within_csm(table, 8) || !arc::is_within_csm(values, 4) {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: the ARC's telemetry table pointer {table:#x} (8 bytes) or value pointer {values:#x} (4 bytes) is outside its CSM"
            );
            return Err(status);
        }
        let version = self.arc_word(arc_tile, table)?;
        let entries = self.arc_word(arc_tile, table + 4)?;
        // The header is two words and the tag table follows it.
        let tag_table = 8 + 4 * u64::from(entries);
        // The header word is `major << 16 | minor << 8 | patch`, so the major
        // version is its top byte, exactly as the driver reads it
        // (`blackhole.c:485-497`). Comparing the whole word would refuse every
        // firmware whose version is not literally 1.
        if ((version >> 16) & 0xFF) > arc::TELEMETRY_MAX_MAJOR_VERSION
            || entries > arc::TELEMETRY_MAX_ENTRIES
            || !arc::is_within_csm(table, tag_table)
        {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: the ARC's telemetry header {version:#010x} names major {} (at most {}), {entries} entries (at most {}) and a {tag_table} byte table, which the CSM at {table:#x} cannot hold",
                (version >> 16) & 0xFF,
                arc::TELEMETRY_MAX_MAJOR_VERSION,
                arc::TELEMETRY_MAX_ENTRIES
            );
            return Err(status);
        }
        let mut enabled = None;
        for i in 0..u64::from(entries) {
            let entry = self.arc_word(arc_tile, table + 8 + 4 * i)?;
            if entry & 0xFFFF != u32::from(arc::tag::ENABLED_TENSIX_COL) {
                continue;
            }
            let at = values + 4 * u64::from(entry >> 16);
            if !arc::is_within_csm(at, 4) {
                let status = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {status}: the ENABLED_TENSIX_COL value at {at:#x} (entry {entry:#010x} of the table at {table:#x}) is outside the ARC's CSM"
                );
                return Err(status);
            }
            enabled = Some(self.arc_word(arc_tile, at)?);
        }
        // The tag is the *enabled* word; `from_enabled_column_mask` reads it the
        // way tt-metal does (complement over the fourteen harvestable bits, then
        // the count), which is also where bits above the fourteen columns are
        // masked off.
        let mask = enabled.ok_or_else(|| {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!("libskamandros: {status}: none of the ARC's {entries} telemetry entries carries tag ENABLED_TENSIX_COL");
            status
        })?;
        tt_isa::arch::blackhole::noc::grid::Tensix::from_enabled_column_mask(mask).ok_or_else(
            || {
                let status = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!("libskamandros: {status}: the ENABLED_TENSIX_COL mask {mask:#010x} is not a grid of Blackhole's Tensix columns");
                status
            },
        )
    }

    /// One word of the ARC's address space, through the window: its reset-unit
    /// scratch and its CSM are ordinary tile addresses.
    fn arc_word(&mut self, arc_tile: NocCoord, address: u64) -> Result<u32, ttStatus> {
        let mut bytes = [0u8; 4];
        self.window_read(arc_tile, address, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// One ARC telemetry tag's value, or `None` if the table does not carry it.
    ///
    /// The walk is `probe_dram`'s: the pointers come from the ARC's reset-unit
    /// scratch, the table's two header words give the version and the entry
    /// count, and each tag entry is `tag | offset << 16` into the value block.
    /// Every address firmware supplied is bounded by the CSM first, because a
    /// CSM read is a NoC read and an unmapped ARC address hangs the host.
    fn arc_tag(&mut self, tag: u16) -> Result<Option<u32>, ttStatus> {
        use tt_isa::arch::blackhole::arc;
        let arc_tile = arc::arc_tile();
        let table = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_PTR)?);
        let values = u64::from(self.arc_word(arc_tile, arc::TELEMETRY_DATA)?);
        if !arc::is_within_csm(table, 8) || !arc::is_within_csm(values, 4) {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: tag {tag:#06x}: the ARC's telemetry table pointer {table:#x} (8 bytes) or value pointer {values:#x} (4 bytes) is outside its CSM"
            );
            return Err(status);
        }
        let version = self.arc_word(arc_tile, table)?;
        let entries = self.arc_word(arc_tile, table + 4)?;
        if ((version >> 16) & 0xFF) > arc::TELEMETRY_MAX_MAJOR_VERSION
            || entries > arc::TELEMETRY_MAX_ENTRIES
            || !arc::is_within_csm(table, 8 + 4 * u64::from(entries))
        {
            let status = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {status}: tag {tag:#06x}: the ARC's telemetry header {version:#010x} names major {} (at most {}), {entries} entries (at most {}) and a {} byte table, which the CSM at {table:#x} cannot hold",
                (version >> 16) & 0xFF,
                arc::TELEMETRY_MAX_MAJOR_VERSION,
                arc::TELEMETRY_MAX_ENTRIES,
                8 + 4 * u64::from(entries)
            );
            return Err(status);
        }
        let mut found = None;
        for i in 0..u64::from(entries) {
            let entry = self.arc_word(arc_tile, table + 8 + 4 * i)?;
            if entry & 0xFFFF != u32::from(tag) {
                continue;
            }
            let at = values + 4 * u64::from(entry >> 16);
            if !arc::is_within_csm(at, 4) {
                let status = ttStatus::TT_ERROR_TELEMETRY;
                eprintln!(
                    "libskamandros: {status}: tag {tag:#06x}: its value at {at:#x} (entry {entry:#010x} of the table at {table:#x}) is outside the ARC's CSM"
                );
                return Err(status);
            }
            found = Some(self.arc_word(arc_tile, at)?);
        }
        Ok(found)
    }

    /// One message on the ARC's application queue, exactly as tt-metal sends
    /// one (`BlackholeArcMessageQueue::send_message`,
    /// `blackhole_arc_message_queue.cpp:101-142`), and its exit code.
    ///
    /// The queue control block is the address SCRATCH_RAM[11] publishes; its
    /// first word is the first queue's ARC address and bits 32-39 are the entries
    /// in each queue, with queue [`ARC_APPLICATION_QUEUE`] at
    /// `base + index * (32 + 2 * entries * 32)` bytes
    /// (`get_blackhole_arc_message_queue`, `blackhole_arc_message_queue.cpp:144-167`).
    /// A queue is an eight-word header of double-wrapping read/write pointers
    /// followed by a request buffer and a response buffer of eight-word entries.
    /// The request is written at the write pointer, the pointer is bumped, and
    /// the ARC is rung with the APB doorbell; the response is taken from the
    /// response buffer once its write pointer moves, and its read pointer is
    /// bumped.
    fn arc_msg(&mut self, code: u32) -> Result<u32, ttStatus> {
        use tt_isa::arch::blackhole::arc;
        let arc_tile = arc::arc_tile();
        let qcb = u64::from(self.arc_word(arc_tile, arc::reset_scratch(11))?);
        if !arc::is_within_csm(qcb, 8) {
            let refused = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {refused}: the ARC's message-queue control block is at {qcb:#x}, outside its CSM"
            );
            return Err(refused);
        }
        let mut block = [0u8; 8];
        self.window_read(arc_tile, qcb, &mut block)?;
        let base = u64::from(u32::from_le_bytes(
            block[0..4].try_into().expect("four bytes"),
        ));
        let entries =
            u64::from(u32::from_le_bytes(block[4..8].try_into().expect("four bytes")) & 0xFF);
        if base == 0 || entries == 0 {
            let refused = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {refused}: the ARC published no message queue (base {base:#x}, {entries} entries)"
            );
            return Err(refused);
        }
        let queue_bytes = ARC_QUEUE_HEADER_BYTES + 2 * entries * ARC_QUEUE_ENTRY_BYTES;
        let queue = base + ARC_APPLICATION_QUEUE * queue_bytes;
        if !arc::is_within_csm(queue, queue_bytes) {
            let refused = ttStatus::TT_ERROR_TELEMETRY;
            eprintln!(
                "libskamandros: {refused}: the ARC's application queue at {queue:#x} ({queue_bytes} bytes) is outside its CSM"
            );
            return Err(refused);
        }
        let slots = 2 * entries;
        let started = std::time::Instant::now();

        // Room in the request buffer: it is full when the read pointer is one
        // buffer behind the write pointer (`push_request`,
        // `blackhole_arc_message_queue.cpp:53-70`).
        let write_at = queue + 4 * ARC_REQUEST_WPTR;
        let mut wptr = u64::from(self.arc_word(arc_tile, write_at)?);
        loop {
            let rptr = u64::from(self.arc_word(arc_tile, queue + 4 * ARC_REQUEST_RPTR)?);
            if (rptr as i64 - wptr as i64).unsigned_abs() != entries {
                break;
            }
            if started.elapsed() >= ARC_MESSAGE_TIMEOUT {
                let refused = ttStatus::TT_ERROR_DEVICE;
                eprintln!(
                    "libskamandros: {refused}: the ARC's request queue for message {code:#04x} is still full after {ARC_MESSAGE_TIMEOUT:?} (write pointer {wptr}, read pointer {rptr}, {entries} entries a buffer)"
                );
                return Err(refused);
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let mut request = [0u8; ARC_QUEUE_ENTRY_BYTES as usize];
        request[0..4].copy_from_slice(&code.to_le_bytes());
        let entry = queue + ARC_QUEUE_HEADER_BYTES + (wptr % entries) * ARC_QUEUE_ENTRY_BYTES;
        self.window_write(arc_tile, entry, &request)?;
        wptr = (wptr + 1) % slots;
        self.window_write(arc_tile, write_at, &(wptr as u32).to_le_bytes())?;

        // Ring the doorbell: tt-metal writes `ARC_FW_INT_VAL` to `ARC_FW_INT_ADDR`
        // through the APB, which is BAR0 when the PCIe tile is at X 11 and the
        // ARC's NoC aperture otherwise (`write_to_arc_apb`,
        // `blackhole_tt_device.cpp:237-257`). The X comes from the NIU's node-id
        // register, as tt-metal reads it; `NIU_CFG_0`'s low bits are reserved.
        let mut node = [0u8; 4];
        self.link.mem_read(BAR0_BASE + NIU_NODE_ID, &mut node);
        if u32::from_le_bytes(node) & 0x3F == 11 {
            self.bar_write32(ARC_APB_BAR0 + ARC_FW_INT_ADDR, ARC_FW_INT_VAL)?;
        } else {
            self.window_write(
                arc_tile,
                ARC_APB_NOC + ARC_FW_INT_ADDR,
                &ARC_FW_INT_VAL.to_le_bytes(),
            )?;
        }

        // The response: its buffer's write pointer moves off the read pointer
        // (`pop_response`, `blackhole_arc_message_queue.cpp:72-99`).
        let read_at = queue + 4 * ARC_RESPONSE_RPTR;
        let mut rptr = u64::from(self.arc_word(arc_tile, read_at)?);
        loop {
            let wptr = u64::from(self.arc_word(arc_tile, queue + 4 * ARC_RESPONSE_WPTR)?);
            if wptr != rptr {
                break;
            }
            if started.elapsed() >= ARC_MESSAGE_TIMEOUT {
                let refused = ttStatus::TT_ERROR_DEVICE;
                eprintln!(
                    "libskamandros: {refused}: no ARC response to message {code:#04x} after {ARC_MESSAGE_TIMEOUT:?} (response write pointer stayed at {rptr}, {entries} entries a buffer)"
                );
                return Err(refused);
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let mut response = [0u8; ARC_QUEUE_ENTRY_BYTES as usize];
        let at =
            queue + ARC_QUEUE_HEADER_BYTES + (entries + rptr % entries) * ARC_QUEUE_ENTRY_BYTES;
        self.window_read(arc_tile, at, &mut response)?;
        rptr = (rptr + 1) % slots;
        self.window_write(arc_tile, read_at, &(rptr as u32).to_le_bytes())?;

        let word = u32::from_le_bytes(response[0..4].try_into().expect("four bytes"));
        let status = word & 0xFF;
        if status >= ARC_RESPONSE_OK_LIMIT {
            let refused = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {refused}: the ARC refused message {code:#04x} with response status {status:#04x} (the limit for a success is below {ARC_RESPONSE_OK_LIMIT:#04x})"
            );
            return Err(refused);
        }
        Ok(word >> 16)
    }

    /// Put the chip at its busy or idle operating point, and wait until both
    /// telemetry rails show it: tt-metal's `Chip::set_power_state`
    /// (`chip.cpp:216-238`) and `wait_for_aiclk_value` (`chip.cpp:240-296`),
    /// with the settle criterion of metalium-rs's `Device::set_busy`
    /// (`arc_msg.rs:141-180`).
    ///
    /// The message is `AICLK_GO_BUSY` or `AICLK_GO_LONG_IDLE`. The ARC
    /// acknowledges at once; AICLK and VCORE then take tens of milliseconds to
    /// reach their new values (measured 30-66 ms on p150a), and compute issued
    /// in that window runs at the idle point where the Matrix Unit's `Src`
    /// reads are unreliable. Settled means the pair moved from its value before
    /// the message (or 200 ms passed for a chip already there) and then three
    /// consecutive 5 ms samples agree. A pair that never settles within
    /// [`POWER_SETTLE_TIMEOUT`] is refused rather than assumed, because the
    /// caller cannot tell busy from idle otherwise. The measured transition is
    /// printed: this is the element the entry records.
    ///
    /// Nothing here resets the board: no `RESET_DEVICE` ioctl, no ARC reset
    /// message, no backend pulse. It only moves the clock.
    pub fn set_power_state(&mut self, busy: bool) -> Result<(), ttStatus> {
        if self.link.is_simulated() {
            return Ok(());
        }
        // tt-metal skips the idle message when the chip is already there
        // (`LocalChip::close_device`, `local_chip.cpp:195-211`).
        if !busy && self.arc_tag(tt_isa::arch::blackhole::arc::tag::AICLK)? == Some(AICLK_IDLE) {
            self.busy = false;
            return Ok(());
        }
        let before = self.power_sample()?;
        let code = if busy {
            AICLK_GO_BUSY
        } else {
            AICLK_GO_LONG_IDLE
        };
        let exit = self.arc_msg(code)?;
        if exit != 0 {
            let refused = ttStatus::TT_ERROR_DEVICE;
            eprintln!(
                "libskamandros: {refused}: the ARC returned exit code {exit} for AICLK message {code:#04x} (busy {busy})"
            );
            return Err(refused);
        }
        let start = std::time::Instant::now();
        let mut recent: Vec<(Option<u32>, Option<u32>)> = Vec::new();
        loop {
            let now = self.power_sample()?;
            recent.push(now);
            let changed = now != before || start.elapsed() >= POWER_SETTLE_GRACE;
            let n = recent.len();
            if changed && n >= 3 && recent[n - 1] == recent[n - 2] && recent[n - 2] == recent[n - 3]
            {
                let settled = start.elapsed();
                eprintln!(
                    "libskamandros: chip power: {} settled in {:.1} ms (AICLK {:?} -> {:?} MHz, VCORE {:?} -> {:?} mV)",
                    if busy { "busy" } else { "idle" },
                    settled.as_secs_f64() * 1e3,
                    before.0,
                    now.0,
                    before.1,
                    now.1,
                );
                self.busy = busy;
                return Ok(());
            }
            if start.elapsed() >= POWER_SETTLE_TIMEOUT {
                let refused = ttStatus::TT_ERROR_DEVICE;
                eprintln!(
                    "libskamandros: {refused}: chip power: {}: AICLK/VCORE did not settle after message {code:#04x} within {POWER_SETTLE_TIMEOUT:?}; before {before:?}, last {now:?}",
                    if busy { "busy" } else { "idle" }
                );
                return Err(refused);
            }
            std::thread::sleep(POWER_SETTLE_POLL);
        }
    }

    /// The two telemetry rails a power-state change moves: AICLK in MHz and
    /// VCORE in mV. A tag the firmware does not publish reads `None`, exactly
    /// as [`Device::arc_tag`] reports it; the settle poll then compares the
    /// absent value like any other.
    fn power_sample(&mut self) -> Result<(Option<u32>, Option<u32>), ttStatus> {
        let aiclk = self.arc_tag(tt_isa::arch::blackhole::arc::tag::AICLK)?;
        let vcore = self.arc_tag(TELEMETRY_VCORE)?;
        Ok((aiclk, vcore))
    }

    /// Target `tile` for the low-level accessors (`l1_write`, `read32`, the
    /// launch messages, the program cache). One launch selects each of its
    /// tiles in turn.
    pub fn select(&mut self, tile: NocCoord) {
        self.tile = tile;
    }

    /// The tile the low-level accessors currently target.
    pub(crate) fn selected_tile(&self) -> NocCoord {
        self.tile
    }

    /// Tensix rows in the logical grid (`grid.y` runs `0..rows`).
    pub fn rows(&self) -> usize {
        self.tiles.len() / self.columns
    }

    /// The physical tile at logical `(x, y)`. `tt_metal`'s logical grid is the
    /// worker grid: `absolute_logical_x/y` are these coordinates, and the
    /// physical tile follows the column list.
    pub fn tile_at(&self, x: u32, y: u32) -> Result<NocCoord, ttStatus> {
        if x as usize >= self.columns || y as usize >= self.rows() {
            let status = ttStatus::TT_ERROR_GRID;
            eprintln!(
                "libskamandros: {status}: logical ({x}, {y}) is outside the grid, which is {} columns by {} rows",
                self.columns,
                self.rows()
            );
            return Err(status);
        }
        Ok(self.tiles[y as usize * self.columns + x as usize])
    }

    /// The chip's `ENABLED_GDDR` word, for the data mover's `USABLE` mailbox.
    ///
    /// Zero when the architecture's DRAM is not known yet: a mover that reads
    /// it sees no usable channel instead of a Blackhole mask.
    pub fn dram_mask(&self) -> u32 {
        self.dram.map_or(0, DramModel::enabled_mask)
    }

    /// Every channel's logical index, in logical order.
    pub fn dram_channels(&self) -> Vec<u8> {
        self.dram.map_or_else(Vec::new, DramModel::channels)
    }

    /// The NoC endpoint a channel's DRAM is reached through, packed as
    /// [`Endpoint::hi`] calls it (`x | y << 6`). The dispatcher reads a
    /// module's record with this as the request's high address word, so it
    /// needs no DRAM table of its own -- and the table it could read
    /// (`Dram::FULL`) is not the open chip's when a bank is fused.
    pub(crate) fn dram_endpoint(&self, channel: u8) -> Result<NocCoord, ttStatus> {
        self.dram()?.endpoint(channel).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!("libskamandros: {status}: this chip's DRAM model has no channel {channel}");
            status
        })
    }

    /// Host L1 bytes written since this device opened.
    pub fn host_l1_bytes(&self) -> u64 {
        self.host_l1_bytes
    }

    /// Host DRAM bytes written since this device opened.
    pub fn host_dram_bytes(&self) -> u64 {
        self.host_dram_bytes
    }

    /// The channel a flat DRAM address lives on, and its offset inside that
    /// channel.
    ///
    /// An address is `channel * channel_bytes + offset`, the same shape
    /// tt-metal gives a bank: `bank_id * bank_size + offset`, with the bank's
    /// NoC endpoint resolved from the bank id (`get_noc_addr_from_bank_id`,
    /// `dataflow_api_addrgen.h:516-533`). Splitting it needs no table: the
    /// channel is the quotient and the offset the remainder.
    pub(crate) fn dram_at(&self, address: u64) -> Result<(u8, u64), ttStatus> {
        if address & INTERLEAVED_TAG != 0 {
            // A striped tensor has no single channel; its pages do.
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: {address:#x} is a striped-tensor handle (bit 63 set), not a flat DRAM address"
            );
            return Err(status);
        }
        let dram = self.dram()?;
        let channel_bytes = dram.channel_bytes();
        let channel = address / channel_bytes;
        let offset = address % channel_bytes;
        let channel = u8::try_from(channel)
            .ok()
            .filter(|index| dram.endpoint(*index).is_some())
            .ok_or_else(|| {
                let status = ttStatus::TT_ERROR_DRAM_RANGE;
                eprintln!("libskamandros: {status}: {address:#x} is channel {channel} of {channel_bytes} byte channels, which this chip has no endpoint for");
                status
            })?;
        Ok((channel, offset))
    }

    /// Reserve `bytes` of DRAM, 64-byte aligned, and return its flat address
    /// (`channel * CHANNEL_BYTES + offset`). This is what a caller passes back
    /// to `ttMemcpy` and `ttLaunch`.
    /// The channel is the one with the most free space, as tt-metal's
    /// `ChannelAllocator` picks a bank — `free_size` per bank and the largest
    /// first (`allocator.cpp:57-100`, `bank_manager.cpp:417-446`). No range is
    /// ever freed here, so "most free" is "least used".
    /// Reserve `bytes` of DRAM in `page`-sized pages, striped across the
    /// channels, and return the tagged handle a launch names it by.
    pub fn alloc(&mut self, bytes: usize, page: usize) -> Result<u64, ttStatus> {
        self.alloc_interleaved(bytes, page)
    }

    pub fn alloc_dram(&mut self, bytes: usize) -> Result<u64, ttStatus> {
        if bytes == 0 {
            let status = ttStatus::TT_ERROR_ALLOC_ZERO;
            eprintln!("libskamandros: {status}: a DRAM allocation of 0 bytes was requested");
            return Err(status);
        }
        let bytes = bytes as u64;
        let dram = self.dram()?;
        let channel_bytes = dram.channel_bytes();
        let mut best: Option<(u8, u64)> = None;
        for index in dram.channels() {
            let used = self.dram_used[usize::from(index)];
            let at = used.next_multiple_of(64);
            let fits = at
                .checked_add(bytes)
                .is_some_and(|end| end <= channel_bytes);
            if fits && best.is_none_or(|(_, free)| used < free) {
                best = Some((index, used));
            }
        }
        let Some((index, used)) = best else {
            let status = ttStatus::TT_ERROR_DRAM_FULL;
            eprintln!(
                "libskamandros: {status}: no channel of {channel_bytes} bytes holds {bytes} more bytes; the cursors are {:?}",
                self.dram_used
            );
            return Err(status);
        };
        let at = used.next_multiple_of(64);
        self.dram_used[usize::from(index)] = at + bytes;
        Ok(u64::from(index) * channel_bytes + at)
    }

    /// Reserve a tensor whose pages are striped across the channels, and
    /// return its handle.
    ///
    /// Page `p` lives on channel `p % channels` at
    /// `base + (p / channels) * page`, and **`base` is the same in every
    /// channel**. That is tt-metal's interleaved layout: every bank is given
    /// `ceil(pages / num_banks)` pages at one offset, the page's bank is its
    /// index modulo the bank count, and the address generator adds the bank's
    /// compile-time endpoint and offset (`AllocatorImpl::allocate` for an
    /// interleaved buffer, and `dataflow_api_addrgen.h:281-305,516-533`).
    /// One base for all banks is what lets a launch name a tensor with one
    /// 32-bit word; the per-channel table the old form carried existed only
    /// because each channel's share could start at its own offset.
    ///
    /// Every channel books the same `ceil(pages / channels)` pages, so a
    /// tensor whose page count is not a multiple of the channel count leaves
    /// up to `(channels - 1) * page` bytes unused on the high channels. That
    /// is the price of one base: a per-channel share cannot be addressed by
    /// one 32-bit word. A channel's own gap up to the common base is returned
    /// to that channel's free list, so a single-channel allocation still uses
    /// it.
    ///
    /// The handle is a tag and an index: no DRAM address has bit 63 set, so a
    /// handle can be told from one, and [`Device::dram_write`] and the launch
    /// read the layout back from it.
    pub fn alloc_interleaved(&mut self, bytes: usize, page: usize) -> Result<u64, ttStatus> {
        if bytes == 0 || page == 0 {
            let status = ttStatus::TT_ERROR_ALLOC_ZERO;
            eprintln!(
                "libskamandros: {status}: a striped allocation was asked for {bytes} bytes in {page} byte pages"
            );
            return Err(status);
        }
        let dram = self.dram()?;
        let channel_bytes = dram.channel_bytes();
        if page as u64 > channel_bytes {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: a {page} byte page is larger than the {channel_bytes} bytes a channel holds"
            );
            return Err(status);
        }
        let pages = bytes.div_ceil(page);
        let channels = dram.channels();
        let count = channels.len();
        // The share every channel books: the pages that land on the fullest
        // channel, at one offset. Both are needed for the common base.
        let share = pages.div_ceil(count) * page;
        let need = share as u64;
        // The base is one number: a freed striped extent first, else the
        // highest cursor across the channels. Nothing is booked until it is
        // known to fit every channel.
        let mut reuse = None;
        for (extent, (base, len)) in self.striped_free.iter().enumerate() {
            let at = base.next_multiple_of(64);
            let skip = at - base;
            if len.saturating_sub(skip) >= need {
                reuse = Some((extent, at));
                break;
            }
        }
        let at = match reuse {
            Some((_, at)) => at,
            None => channels
                .iter()
                .map(|index| self.dram_used[usize::from(*index)])
                .max()
                .unwrap_or(0)
                .next_multiple_of(64),
        };
        let end = at.checked_add(need).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DRAM_ADDRESS_OVERFLOW;
            eprintln!(
                "libskamandros: {status}: a striped allocation at {at:#x} with {need} bytes per channel overflows the address space"
            );
            status
        })?;
        if end > channel_bytes {
            let status = ttStatus::TT_ERROR_DRAM_FULL;
            eprintln!(
                "libskamandros: {status}: a striped allocation of {bytes} bytes in {page} byte pages needs {need} bytes on every channel at base {at:#x}, and would end at {end:#x}, past the {channel_bytes} bytes a channel holds"
            );
            return Err(status);
        }
        if let Some((extent, at)) = reuse {
            let (fbase, flen) = self.striped_free.remove(extent);
            // The alignment head (`at - fbase`, under 64 bytes) holds no
            // 64-aligned address and is dropped; the tail goes back.
            let rest = at + need;
            let rest_len = flen - (at - fbase) - need;
            if rest_len > 0 {
                self.striped_free.push((rest, rest_len));
            }
        }
        for index in &channels {
            let slot = usize::from(*index);
            if self.dram_used[slot] < at {
                let gap = at - self.dram_used[slot];
                self.dram_free[slot].push((self.dram_used[slot], gap));
            }
            self.dram_used[slot] = self.dram_used[slot].max(end);
        }
        let index = self.interleaved.len() as u64;
        self.interleaved.push(Interleaved {
            page: page as u32,
            base: at as u32,
            bytes,
            live: true,
        });
        Ok(INTERLEAVED_TAG | index)
    }

    /// Return a striped tensor's pages to the free lists, so a later
    /// [`Device::alloc_interleaved`] reuses the same bytes.
    ///
    /// Only a live handle [`Device::alloc_interleaved`] returned is freed: a
    /// DRAM address is refused (it is not a handle), an unknown index is
    /// refused, and a second free of the same handle is refused — the slot
    /// stays as a tombstone, so a handle never names a different tensor
    /// later. Launches are synchronous, so no queued launch can still name a
    /// handle freed before the next call; freeing from two threads at once is
    /// the runtime lock's business, as with every other entry. Pure
    /// bookkeeping: no card access, so a wedged device still frees.
    pub fn free_tensor(&mut self, handle: u64) -> Result<(), ttStatus> {
        if handle & INTERLEAVED_TAG == 0 {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: {handle:#x} is a DRAM address, not a striped-tensor handle from ttMemAlloc; only handles free"
            );
            return Err(status);
        }
        let index = (handle & !INTERLEAVED_TAG) as usize;
        let slot = self.interleaved.get(index).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!("libskamandros: {status}: {handle:#x} names no striped tensor this device allocated ({} allocated)", self.interleaved.len());
            status
        })?;
        if !slot.live {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: {handle:#x} was already freed; a handle frees exactly once"
            );
            return Err(status);
        }
        let (bytes, page, base) = (slot.bytes, slot.page as usize, slot.base);
        self.interleaved[index].live = false;
        let pages = bytes.div_ceil(page);
        let count = self.dram()?.channels().len();
        // Every channel held the same `ceil(pages / channels)` pages at the
        // same base, so the freed extent is one channel-uniform range.
        let need = pages.div_ceil(count) * page;
        self.striped_free.push((u64::from(base), need as u64));
        Ok(())
    }

    /// The layout a striped tensor's handle names, if `address` is a live
    /// handle. A freed handle names nothing — its slot is a tombstone — so a
    /// transfer or launch naming one is refused at the caller's match, never
    /// given the bytes a later allocation reuses.
    pub fn interleaved_at(&self, address: u64) -> Option<&Interleaved> {
        if address & INTERLEAVED_TAG == 0 {
            return None;
        }
        self.interleaved
            .get((address & !INTERLEAVED_TAG) as usize)
            .filter(|slot| slot.live)
    }

    /// One striped tensor's pages, host side: page `p` goes to channel
    /// `p % channels`, as the core's address arithmetic expects.
    pub(crate) fn dram_write_interleaved(
        &mut self,
        handle: u64,
        bytes: &[u8],
    ) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        let (page, base) = match self.interleaved_at(handle) {
            Some(layout) => (layout.page as usize, u64::from(layout.base)),
            None => {
                let status = ttStatus::TT_ERROR_DRAM_RANGE;
                eprintln!(
                    "libskamandros: {status}: {handle:#x} names no live striped tensor this device allocated ({} allocated, freed handles name nothing)",
                    self.interleaved.len()
                );
                return Err(status);
            }
        };
        let channel_bytes = self.dram()?.channel_bytes();
        let channels = self.dram()?.channels().len();
        for (index, chunk) in bytes.chunks(page).enumerate() {
            let bank = index % channels;
            let at = u64::from(bank as u32) * channel_bytes
                + base
                + (index / channels) as u64 * page as u64;
            self.dram_write(at, chunk)?;
        }
        Ok(())
    }

    pub(crate) fn dram_read_interleaved(
        &mut self,
        handle: u64,
        out: &mut [u8],
    ) -> Result<(), ttStatus> {
        let (page, base) = match self.interleaved_at(handle) {
            Some(layout) => (layout.page as usize, u64::from(layout.base)),
            None => {
                let status = ttStatus::TT_ERROR_DRAM_RANGE;
                eprintln!(
                    "libskamandros: {status}: {handle:#x} names no live striped tensor this device allocated ({} allocated, freed handles name nothing)",
                    self.interleaved.len()
                );
                return Err(status);
            }
        };
        let channels = self.dram()?.channels().len();
        let channel_bytes = self.dram()?.channel_bytes();
        for (index, chunk) in out.chunks_mut(page).enumerate() {
            let bank = index % channels;
            let at = u64::from(bank as u32) * channel_bytes
                + base
                + (index / channels) as u64 * page as u64;
            self.dram_read(at, chunk)?;
        }
        Ok(())
    }

    /// The endpoint high word a program names for the channel `address` lives
    /// on.
    ///
    /// A DRAM address is a bank id and an offset; the NoC endpoint is the
    /// bank's, resolved per NIU (`get_noc_addr_from_bank_id` adds
    /// `bank_to_dram_offset[bank_id]` to the offset and the packed endpoint to
    /// the high word, `dataflow_api_addrgen.h:516-533`). The reader and the
    /// writer use opposite NoCs, and the endpoints differ between them.
    ///
    /// Bytes in one DRAM channel of this chip.
    pub fn dram_channel_bytes(&self) -> Result<u64, ttStatus> {
        Ok(self.dram()?.channel_bytes())
    }

    /// The enabled DRAM channels' indices, in the allocator's stripe order.
    pub fn dram_channel_ids(&self) -> Result<Vec<u8>, ttStatus> {
        Ok(self.dram()?.channels())
    }

    /// Blackhole's two-NoC endpoint word; Quasar's addresses carry the
    /// coordinate at bit 36 (`tt_isa::arch::quasar::noc`) and no launch builds
    /// one yet, so a Quasar address is refused rather than packed the wrong way.
    pub fn dram_hi(
        &self,
        address: u64,
        niu: tt_isa::arch::blackhole::noc::niu::Niu,
    ) -> Result<u32, ttStatus> {
        let (index, _) = self.dram_at(address)?;
        match self.dram()? {
            DramModel::Blackhole(dram) => {
                let channel = dram.channel(index).ok_or_else(|| {
                    let status = ttStatus::TT_ERROR_DRAM_RANGE;
                    eprintln!("libskamandros: {status}: Blackhole's DRAM table has no channel {index} (address {address:#x})");
                    status
                })?;
                let ep = channel.preferred(niu);
                Ok(Endpoint {
                    x: ep.x(),
                    y: ep.y(),
                    addr: 0,
                }
                .hi())
            }
            // One NIU, one endpoint per channel, and the coordinate is the
            // transaction's own register (`tt_isa::arch::quasar::noc`).
            DramModel::Quasar(dram) => {
                let channel = dram.channel(index).ok_or_else(|| {
                    let status = ttStatus::TT_ERROR_DRAM_RANGE;
                    eprintln!("libskamandros: {status}: Quasar's DRAM table has no channel {index} (address {address:#x})");
                    status
                })?;
                let ep = channel.preferred();
                Ok(Endpoint {
                    x: ep.x(),
                    y: ep.y(),
                    addr: 0,
                }
                .hi())
            }
        }
    }

    /// Write `bytes` to DRAM at a flat address.
    pub fn dram_write(&mut self, address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.dram_dirty = true;
        self.host_dram_bytes = self.host_dram_bytes.saturating_add(bytes.len() as u64);
        if address & INTERLEAVED_TAG != 0 {
            if crate::host_dma::admits(self, bytes.len()) {
                return self.mover_write_interleaved(address, bytes);
            }
            return self.dram_write_interleaved(address, bytes);
        }
        let dram = self.dram()?;
        let (index, offset) = self.dram_at(address)?;
        if offset
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > dram.channel_bytes())
        {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: a write of {} bytes at {address:#x} (channel {index}, offset {offset:#x}) runs past the {} bytes a channel holds",
                bytes.len(),
                dram.channel_bytes()
            );
            return Err(status);
        }
        if crate::host_dma::admits(self, bytes.len()) {
            return self.mover_write_channel(index, offset, bytes);
        }
        let ep = dram.endpoint(index).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!("libskamandros: {status}: this chip's DRAM model has no endpoint for channel {index} (write at {address:#x})");
            status
        })?;
        if DMA_ENABLED && bytes.len() >= DMA_MIN && self.dma_write(ep, offset, bytes)? {
            // The engine's completion flag is the transfer's witness; the window
            // read is a second one, from the endpoint the data went out of.
            if bytes.len() >= 4 {
                let last = offset + bytes.len() as u64 - 4;
                let mut word = [0u8; 4];
                self.window_read(ep, last, &mut word)?;
            }
            return Ok(());
        }
        self.window_write(ep, offset, bytes)?;
        // A write is visible through the endpoint it went out of: read the last
        // word back through it.
        if bytes.len() >= 4 {
            let last = offset + bytes.len() as u64 - 4;
            let mut word = [0u8; 4];
            self.window_read(ep, last, &mut word)?;
        }
        Ok(())
    }

    /// Has the host written DRAM since the last launch's barrier?
    pub fn dram_dirty(&self) -> bool {
        self.dram_dirty
    }

    /// Record that every host DRAM write so far has been made visible, so a
    /// launch with no new writes does not pay for another barrier.
    pub fn mark_dram_clean(&mut self) {
        self.dram_dirty = false;
    }

    /// Read DRAM at a flat address.
    pub fn dram_read(&mut self, address: u64, out: &mut [u8]) -> Result<(), ttStatus> {
        if address & INTERLEAVED_TAG != 0 {
            if crate::host_dma::admits_download(self, out.len()) {
                return self.mover_read_interleaved(address, out);
            }
            return self.dram_read_interleaved(address, out);
        }
        let dram = self.dram()?;
        let (index, offset) = self.dram_at(address)?;
        if offset
            .checked_add(out.len() as u64)
            .is_none_or(|end| end > dram.channel_bytes())
        {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!(
                "libskamandros: {status}: a read of {} bytes at {address:#x} (channel {index}, offset {offset:#x}) runs past the {} bytes a channel holds",
                out.len(),
                dram.channel_bytes()
            );
            return Err(status);
        }
        let ep = dram.endpoint(index).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DRAM_RANGE;
            eprintln!("libskamandros: {status}: this chip's DRAM model has no endpoint for channel {index} (read at {address:#x})");
            status
        })?;
        self.window_read(ep, offset, out)
    }

    /// Flush this tile's L1: write the barrier word and wait for it to read
    /// back.
    ///
    /// tt-metal's `l1_membar` -> `insert_host_to_device_barrier`
    /// (`local_chip.cpp:472-508`) writes `0xAA`, waits for the tile to show it,
    /// then does the same with `0xBB`, so a read that returns the value just
    /// written cannot be a leftover from the previous barrier. This keeps that
    /// guarantee with one phase by alternating the value across calls: the word
    /// never already holds the one being written, so a read-back of it is proof
    /// the write landed and, behind it, every earlier L1 write.
    ///
    /// The word is [`tt_isa::arch::blackhole::mailbox::BARRIER`], which no core reads: tt-metal's
    /// own `MEM_L1_BARRIER` would land inside this driver's B image.
    pub fn l1_barrier(&mut self) -> Result<(), ttStatus> {
        // Each architecture keeps the barrier at its own address: Blackhole's
        // is after the mailbox header, Quasar's `MEM_L1_BARRIER` is at 12,
        // before it (`tt_isa::arch::{blackhole,quasar}::mailbox`).
        let barrier = match self.arch {
            Architecture::Blackhole => mailbox::BARRIER,
            Architecture::Quasar => quasar_mailbox::BARRIER,
        };
        let flag = self.barrier_flag;
        self.barrier_flag = if flag == L1_BARRIER_SET {
            L1_BARRIER_RESET
        } else {
            L1_BARRIER_SET
        };
        self.write32(barrier, flag)?;
        let mut polls = 0u32;
        loop {
            if self.read32(barrier)? == flag {
                break;
            }
            polls += 1;
            if polls == L1_BARRIER_POLLS {
                let status = ttStatus::TT_ERROR_DEVICE;
                eprintln!(
                    "libskamandros: {status}: the L1 barrier word at {barrier:#x} of tile ({}, {}) did not show {flag:#04x} in {L1_BARRIER_POLLS} reads; the host's writes are not reaching the tile",
                    self.tile.x(),
                    self.tile.y()
                );
                return Err(status);
            }
        }
        Ok(())
    }

    /// Wait for every L1 store issued to this tile so far to complete, with one
    /// read and no poll.
    ///
    /// A read cannot pass an earlier posted write to the same destination
    /// (PCIe's strong ordering for a requester's posted writes followed by a
    /// non-posted read), so the read's completion is the fence. Unlike
    /// [`Device::l1_barrier`], no word is written and no value is polled: the
    /// launch path uses this once where a publication store must not be seen
    /// before the stores it publishes.
    pub fn l1_fence(&mut self) -> Result<(), ttStatus> {
        let barrier = match self.arch {
            Architecture::Blackhole => mailbox::BARRIER,
            Architecture::Quasar => quasar_mailbox::BARRIER,
        };
        self.read32(barrier)?;
        Ok(())
    }

    /// Write into this tile's L1.
    pub fn l1_write(&mut self, address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        // A direct write invalidates what `stage_words` remembered over this
        // range: the cache may only claim what is actually in L1. A staging
        // range and a later partial write of the same words overlap, so every
        // entry the write touches goes, not just one at the same address.
        self.forget_overlapping(address, bytes.len() as u64);
        self.l1_write_uncached(address, bytes)
    }

    /// Drop the staged-word cache over a range the harts write themselves.
    ///
    /// The cache exists so a repeat launch does not re-send words that have not
    /// changed. That is only sound for memory the host is the sole writer of: a
    /// launch's harts advance the circular-buffer counters in the interface
    /// table and set the ready flag, so the next launch must send its own zeros
    /// over them rather than trust what it staged last time.
    pub fn forget_staged(&mut self, at: u64, len: u64) {
        self.forget_overlapping(at, len);
    }

    fn forget_overlapping(&mut self, at: u64, len: u64) {
        let tile = self.tile;
        self.staged.retain(|&(x, y, address), words| {
            let end = address + 4 * words.len() as u64;
            (x, y) != (tile.x(), tile.y()) || end <= at || at + len <= address
        });
        // A placed program is not only at risk from a write to its own words:
        // the programs are packed by their actual lengths (`Slots::new`), so a
        // *shorter* math program in the next module moves the pack slot down and
        // overwrites the previous module's pack image from below. Keeping that
        // module's `(address, len, hash)` entry would then skip the rewrite and
        // the pack hart would run the other program's tail. Every overlapping
        // write drops the entry, exactly as it does for the word cache.
        self.placed.retain(|&(t, address, words, _)| {
            let end = u64::from(address) + 4 * words;
            t.x() != tile.x() || t.y() != tile.y() || end <= at || at + len <= u64::from(address)
        });
    }

    fn l1_write_uncached(&mut self, address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.check_l1(address, bytes.len())?;
        self.host_l1_bytes = self.host_l1_bytes.saturating_add(bytes.len() as u64);
        let tile = self.tile;
        if DMA_ENABLED && bytes.len() >= DMA_MIN && self.dma_write(tile, address, bytes)? {
            return Ok(());
        }
        self.window_write(tile, address, bytes)
    }

    /// Write `words` at `at` unless they are already there, and then write only
    /// the runs that changed.
    ///
    /// The launch path stages the same core info, argument arrays and launch
    /// words on every tile of every launch. Their contents barely change between
    /// launches (an argument array differs only in the tile's own coordinate
    /// word for a fixed grid), and every unchanged dword is a PCIe store that
    /// need not happen. The cache is per tile and address, and a direct
    /// [`Device::l1_write`] to the same address drops the entry.
    pub fn stage_words(&mut self, at: u64, words: &[u32]) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        if words.is_empty() {
            return Ok(());
        }
        self.check_l1(at, 4 * words.len())?;
        let tile = self.tile;
        let key = (tile.x(), tile.y(), at);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        match self.staged.get(&key).filter(|w| w.len() == words.len()) {
            Some(cached) => {
                let mut start = None;
                for j in 0..=words.len() {
                    let differs = j < words.len() && cached[j] != words[j];
                    match (differs, start) {
                        (true, None) => start = Some(j),
                        (false, Some(s)) => {
                            runs.push((s, j));
                            start = None;
                        }
                        _ => {}
                    }
                }
            }
            None => runs.push((0, words.len())),
        }
        if runs.is_empty() {
            return Ok(());
        }
        self.staged.remove(&key);
        // A partial write leaves the rest of an overlapping range unknown.
        self.forget_overlapping(at, 4 * words.len() as u64);
        for (start, end) in runs {
            let bytes: Vec<u8> = words[start..end]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            self.l1_write_uncached(at + 4 * start as u64, &bytes)?;
        }
        self.staged.insert(key, words.to_vec());
        Ok(())
    }

    /// The module whose staging is complete on every tile of its grid, if any
    /// (`Module::hash` with the resolved grid).
    pub fn installed(&self) -> Option<u64> {
        self.installed
    }

    /// Record that `fingerprint`'s module is staged on every tile of its grid,
    /// so its next launch can be fanned out on the card.
    pub fn note_installed(&mut self, fingerprint: u64) {
        self.installed = Some(fingerprint);
    }

    /// Record where the module now staged on this device's tiles leaves room
    /// for a bulk host transfer ([`crate::module::Module::staging_at`]).
    ///
    /// Written by every install, dispatchable or not: a host-started launch
    /// (`SKAM_NO_DISPATCH=1`) also leaves its cbs and interface tables in L1,
    /// so a download after it must stay above them even though
    /// [`Self::forget_installed`] has dropped the ring bookkeeping.
    pub fn note_staging(&mut self, at: u32, bytes: u32, program_end: u32, module: u64) {
        self.module_plan = Some(StagedModule {
            staging_at: u64::from(at),
            staging_bytes: u64::from(bytes),
            program_end: u64::from(program_end),
            plan_end: u64::from(at),
            module,
        });
    }

    /// The host-DMA staging region on the transfer tile: `(first byte, bytes)`.
    ///
    /// A module's own plan owns L1 from its `program_end` up to its last planned
    /// region, so a transfer may only begin above that. Before any module is
    /// staged nothing has planned L1 and the whole arena is free, so the
    /// default is the arena's floor, aligned the way the mover requires
    /// ([`crate::alloc::staging_base`] of the floor).
    pub(crate) fn staging_region(&self) -> (u64, u64) {
        self.module_plan
            .map(|plan| (plan.staging_at, plan.staging_bytes))
            .unwrap_or_else(|| {
                let at = crate::alloc::staging_base(l1::DATA.base as u32);
                (at, l1::DATA.end - at)
            })
    }

    /// The bytes the installed module owns on every tile of its grid, and the
    /// module itself: `(program_end, plan_end, module)`. `None` before any
    /// module is staged.
    ///
    /// A bulk host transfer stages above `plan_end` (the record's
    /// [`StagedModule::staging_at`]); a base below it is a record that no longer
    /// describes the tile, and [`crate::host_dma`] refuses that transfer instead
    /// of running it.
    pub(crate) fn staged_module(&self) -> Option<StagedModule> {
        self.module_plan
    }

    /// The DRAM record for `module`, written the first time this device sees it.
    /// `cores` is the set this device runs: `Module::cores` on the simulator,
    /// `Module::silicon_cores` on the card.
    pub(crate) fn program_record(
        &mut self,
        module: &crate::module::Module,
        cores: &[Vec<u32>; 3],
    ) -> Result<crate::program_cache::Record, ttStatus> {
        // The cache is a field of `self` and `insert` writes through the
        // device, so it is moved out for the call and put back afterwards. A
        // record is written once; a failure leaves the cache as empty as it
        // was.
        let mut cache = std::mem::take(&mut self.program_cache);
        let result = cache.insert(self, module, cores);
        self.program_cache = cache;
        result
    }

    /// Remember where this launch's CB interface table lives, so a timeout can
    /// print what each buffer's counters say.
    pub fn note_iface(&mut self, at: u32) {
        self.iface_at = at;
    }

    /// Remember where the multicast site block lives, so a timeout can print
    /// the protocol words the expanded kernel waits on.
    pub fn note_site(&mut self, at: u32, count: u32) {
        self.site_at = at;
        self.site_count = count;
    }

    /// The tiles no longer hold a complete installation: the next launch has to
    /// stage it from the host again.
    pub fn forget_installed(&mut self) {
        self.installed = None;
        self.installed_ring = None;
        self.module_plan = None;
    }

    /// Is `tile`'s dispatcher descriptor staged in the grid-independent form?
    pub(crate) fn is_configured(&self, tile: NocCoord) -> bool {
        self.configured.contains(&tile)
    }

    /// Record that `tile` now holds the grid-independent descriptor, so a later
    /// launch of any grid over it stages nothing on it.
    pub(crate) fn note_configured(&mut self, tile: NocCoord) {
        self.configured.insert(tile);
    }

    /// Every tile of `tiles` already holds the grid-independent descriptor.
    pub(crate) fn all_configured(&self, tiles: &[((u32, u32), NocCoord)]) -> bool {
        tiles.iter().all(|(_, tile)| self.configured.contains(tile))
    }

    /// The cached worker list and fan-out rectangle words for `grid`, if this
    /// process last built them for the same grid.
    pub(crate) fn grid_plan(&self, grid: [u32; 2]) -> Option<(&[u32], &[u32])> {
        self.grid_plan
            .as_ref()
            .filter(|(g, _, _)| *g == grid)
            .map(|(_, workers, rects)| (workers.as_slice(), rects.as_slice()))
    }

    /// The launch record already composed for exactly this module, parameter
    /// list, grid and dispatcher tile, as the bytes the window write sends,
    /// with its generation word zeroed.
    ///
    /// The bytes, not the words: converting 147 words to little-endian and
    /// padding the buffer was the largest per-launch cost left (10.5 us in the
    /// debug test build, against 3.6 us to push the block through the window).
    /// The record is fixed for a (module, params, grid, dispatcher), so it is
    /// converted once and only its generation word is patched.
    pub(crate) fn cached_slot_image(
        &self,
        module: u64,
        params: &[u64],
        grid: [u32; 2],
        tile: NocCoord,
    ) -> Option<Vec<u8>> {
        self.slot_image
            .as_ref()
            .filter(|(m, p, g, t, _)| {
                *m == module && p.as_slice() == params && *g == grid && *t == (tile.x(), tile.y())
            })
            .map(|(_, _, _, _, bytes)| bytes.clone())
    }

    /// Remember a composed launch record, as the exact bytes of the window
    /// write. The generation is not part of it: a launch patches that word in,
    /// so the image is reusable until the module, its parameters, its grid or
    /// its dispatcher changes.
    pub(crate) fn note_slot_image(
        &mut self,
        module: u64,
        params: &[u64],
        grid: [u32; 2],
        tile: NocCoord,
        bytes: Vec<u8>,
    ) {
        self.slot_image = Some((module, params.to_vec(), grid, (tile.x(), tile.y()), bytes));
    }

    /// Remember the grid-dependent plan for `grid`.
    pub(crate) fn note_grid_plan(&mut self, grid: [u32; 2], workers: Vec<u32>, rects: Vec<u32>) {
        self.grid_plan = Some((grid, workers, rects));
    }

    /// The descriptors are no longer known to be the grid-independent form:
    /// the next launch that uses the ring stages every tile again.
    pub(crate) fn forget_configured(&mut self) {
        self.configured.clear();
    }

    /// The command ring staged on a dispatcher tile, if one is.
    pub(crate) fn ring(&self) -> Option<Ring> {
        self.installed_ring
    }

    /// Record the ring a full installation staged.
    pub(crate) fn note_ring(&mut self, ring: Ring) {
        self.installed_ring = Some(ring);
    }

    /// This installation has no ring (its launches are host-started).
    pub(crate) fn forget_ring(&mut self) {
        self.installed_ring = None;
    }

    /// Is a timeout still latched on this device?
    pub(crate) fn is_wedged(&self) -> bool {
        self.wedged
    }

    /// Refuse work on a device a timeout left stranded, before any card access.
    ///
    /// The only clear is a fresh [`Device`] (`ttInit` after `ttRelease`), which
    /// performs the reset a person would: the latch must not survive a reopen,
    /// and it must not be cleared by cleanup (`quiesce`) that runs on the same
    /// stranded tile.
    pub(crate) fn refuse_if_wedged(&self) -> Result<(), ttStatus> {
        if !self.wedged {
            return Ok(());
        }
        let status = ttStatus::TT_ERROR_DEVICE_WEDGED;
        eprintln!(
            "libskamandros: {status}: a launch timed out earlier on this device and left a tile stranded; reset the device and reopen it (`ttRelease` then `ttInit`) before another launch, install or copy"
        );
        Err(status)
    }

    /// Wait for every outstanding launch that wrote one of `addresses`, then
    /// let the caller stage its own.
    ///
    /// Finished entries are dropped first, so a long-lived device does not
    /// grow a history of completed launches. A conflict prints the buffer and
    /// both modules, then waits on the older launch's own completion cells —
    /// the ring's done word or the tile's `ACK` — exactly as the install path
    /// already waits for a ring slot.
    pub(crate) fn wait_for_written_buffers(
        &mut self,
        addresses: &[u64],
        module: u64,
    ) -> Result<(), ttStatus> {
        let mut at = 0usize;
        while at < self.outstanding_writes.len() {
            let pending = self.outstanding_writes[at].pending.clone();
            if pending.is_complete(self)? {
                self.outstanding_writes.swap_remove(at);
            } else {
                at += 1;
            }
        }
        let mut index = 0usize;
        while index < self.outstanding_writes.len() {
            let conflict = self.outstanding_writes[index]
                .addresses
                .iter()
                .find(|address| addresses.contains(address))
                .copied();
            let Some(address) = conflict else {
                index += 1;
                continue;
            };
            let older = self.outstanding_writes[index].module;
            let pending = self.outstanding_writes[index].pending.clone();
            eprintln!(
                "libskamandros: launch of module {module:#x} writes DRAM buffer {address:#x}, which the unfinished launch of module {older:#x} also writes; waiting for it (tt-metal's first-write stall, impl/buffers/dispatch.cpp:83-84)"
            );
            pending.await_all(self)?;
            index += 1;
        }
        Ok(())
    }

    /// Record a started launch's written DRAM buffers for the next launch's
    /// conflict check.
    pub(crate) fn note_written_buffers(
        &mut self,
        addresses: Vec<u64>,
        pending: crate::runtime::Pending,
        module: u64,
    ) {
        if addresses.is_empty() {
            return;
        }
        self.outstanding_writes.push(OutstandingWrites {
            addresses,
            pending,
            module,
        });
    }

    /// Forget what `stage_words` remembered about every tile but `tile`: the
    /// on-card dispatcher writes the workers' argument blocks over the NoC,
    /// while this tile's are the ones the host wrote here.
    pub fn forget_staged_except(&mut self, tile: NocCoord) {
        self.staged
            .retain(|&(x, y, _), _| (x, y) == (tile.x(), tile.y()));
    }

    /// Read one dword from the tile (an L1 word or a core register).
    pub fn read32(&mut self, address: u64) -> Result<u32, ttStatus> {
        let mut b = [0u8; 4];
        let tile = self.tile;
        self.window_read(tile, address, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Read one dword through the poll window, so a launch's read of its
    /// completion does not reconfigure the window its record is written
    /// through. On the simulator this is the one window.
    pub(crate) fn read32_poll(&mut self, address: u64) -> Result<u32, ttStatus> {
        let mut b = [0u8; 4];
        let tile = self.tile;
        let window = self.link.poll_window();
        self.window_read_in(window, tile, address, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Write one dword to the tile (an L1 word or a core register).
    pub fn write32(&mut self, address: u64, value: u32) -> Result<(), ttStatus> {
        self.host_l1_bytes = self.host_l1_bytes.saturating_add(4);
        let tile = self.tile;
        self.window_write(tile, address, &value.to_le_bytes())
    }

    /// Write `words` at `at` as one burst, and drop only the staged entry for
    /// exactly this address.
    ///
    /// The launch's slot words are host-written every launch and never read
    /// back as a cached value; going through [`Device::stage_words`] would
    /// compare every word and scan the staging map for overlaps, which is CPU
    /// work proportional to what is already staged rather than to this launch.
    /// The one exact entry removed keeps the cache from claiming a word this
    /// write replaced.
    pub fn write_words(&mut self, at: u64, words: &[u32]) -> Result<(), ttStatus> {
        if words.is_empty() {
            return Ok(());
        }
        self.refuse_if_wedged()?;
        self.check_l1(at, 4 * words.len())?;
        let tile = self.tile;
        self.staged.remove(&(tile.x(), tile.y(), at));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.l1_write_uncached(at, &bytes)
    }

    /// Write one launch record and the ring's write pointer as one
    /// strict-ordered sequence.
    ///
    /// The record is 32-byte aligned and padded to a 32-byte multiple, so the
    /// host writes whole 32-byte stores: the arrays, the tag and the
    /// generation, instead of four stores across a byte-aligned head. The write
    /// pointer follows in the same TLB configuration and ordering, so the card
    /// applies it after the record and the launch needs neither a host fence
    /// nor a second window retarget (both addresses are in the same window).
    pub fn write_record_and_pointer(
        &mut self,
        at: u64,
        bytes: &[u8],
        pointer_at: u64,
        pointer: u32,
    ) -> Result<(), ttStatus> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.refuse_if_wedged()?;
        let tile = self.tile;
        self.staged.remove(&(tile.x(), tile.y(), at));
        self.staged.remove(&(tile.x(), tile.y(), pointer_at));
        self.l1_write_ordered(at, bytes, STRICT_AXI)?;
        self.l1_write_ordered(pointer_at, &pointer.to_le_bytes(), STRICT_AXI)
    }

    /// Write `bytes` through the host window with `ordering`: strict for a
    /// sequence whose later stores publish earlier ones.
    fn l1_write_ordered(
        &mut self,
        address: u64,
        bytes: &[u8],
        ordering: u64,
    ) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.check_l1(address, bytes.len())?;
        self.host_l1_bytes = self.host_l1_bytes.saturating_add(bytes.len() as u64);
        let tile = self.tile;
        self.window_write_ordered(tile, address, bytes, ordering)
    }

    /// Write one dword after dropping any staged claim on it, so a later
    /// `stage_words` cannot skip the write because of a value this direct
    /// store replaced.
    pub fn write32_uncached(&mut self, address: u64, value: u32) -> Result<(), ttStatus> {
        let tile = self.tile;
        self.staged.remove(&(tile.x(), tile.y(), address));
        self.write32(address, value)
    }

    /// Advance simulated time. Nothing happens on the device outside this.
    pub fn clock(&self, n: u32) {
        self.link.clock(n);
    }

    /// Load `image` into L1 and start `core` on it.
    #[cfg(feature = "firmware")]
    pub fn load_and_start(&mut self, core: Core, image: &[u8], at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.load_held(core, image, at)?;
        self.set_core_reset(core, false)
    }

    /// Load `image` at `at` and leave `core` held in reset.
    ///
    /// Everything [`Device::load_and_start`] does except the release: the image,
    /// the reset PC and a cleared status word are in place, so one later write to
    /// `SOFT_RESET_0` starts this core and every other held one at once.
    ///
    /// A core with no reset-PC register is hardwired to its reset PC and is
    /// started by one `jal x0, at` written there, which is how tt-metal starts
    /// BRISC (`generate_risc_startup_addr`, `llrt/hal.cpp:126-149`).
    #[cfg(feature = "firmware")]
    fn load_held(&mut self, core: Core, image: &[u8], at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.hold(core, at)?;
        self.l1_write(at, image)
    }

    /// Everything [`Device::load_held`] does except writing the image: hold
    /// `core`, clear the status word, and point it at `at`.
    ///
    /// A tile whose images arrive over the NoC uses this: the dispatcher's B
    /// writes the bytes (`firmware/src/dispatch.rs`, `replicate_images`), and
    /// the reset state stays the host's, as tt-metal's startup address does
    /// (`generate_risc_startup_addr`, `llrt/hal.cpp:126-149`).
    #[cfg(feature = "firmware")]
    fn hold(&mut self, core: Core, at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.set_core_reset(core, true)?;
        // A stale status word would satisfy the wait before the image runs.
        self.write32(mailbox::STATUS, 0)?;
        let reset_pc = Blackhole::reset_pc_register(core).map_err(|e| {
            let status = ttStatus::TT_ERROR_RESET_PC;
            eprintln!(
                "libskamandros: {status}: Blackhole has no reset-PC register for {core:?}: {e}"
            );
            status
        })?;
        match reset_pc {
            Some(pc) => {
                self.write32(pc, at as u32)?;
                let override_ = Blackhole::reset_pc_override(core)
                    .map_err(|e| {
                        let status = ttStatus::TT_ERROR_RESET_PC;
                        eprintln!(
                            "libskamandros: {status}: Blackhole has no reset-PC override for \
                             {core:?} at {at:#x}: {e}"
                        );
                        status
                    })?
                    .expect("a core with a reset PC has an override");
                let (reg, bit) = override_;
                let current = self.read32(reg)?;
                self.write32(reg, current | bit)?;
            }
            None if at
                == u64::from(Blackhole::default_reset_pc(core).map_err(|e| {
                    let status = ttStatus::TT_ERROR_RESET_PC;
                    eprintln!(
                        "libskamandros: {status}: Blackhole has no default reset PC to compare \
                         {at:#x} with for {core:?}: {e}"
                    );
                    status
                })?) => {}
            None => {
                let entry = i32::try_from(at).ok().filter(|n| *n < 0x8_0000);
                let Some(entry) = entry else {
                    let status = ttStatus::TT_ERROR_RESET_PC;
                    eprintln!(
                        "libskamandros: {status}: {core:?} is hardwired to its reset PC, and {at:#x} is not an address a `jal` there can reach (it must fit i32 and stay below 0x80000)"
                    );
                    return Err(status);
                };
                let jump = crate::riscv::jal(0, entry);
                let entry_pc = Blackhole::default_reset_pc(core).map_err(|e| {
                    let status = ttStatus::TT_ERROR_RESET_PC;
                    eprintln!(
                        "libskamandros: {status}: Blackhole has no default reset PC to write \
                         {core:?}'s jump to {at:#x} at: {e}"
                    );
                    status
                })?;
                self.l1_write(u64::from(entry_pc), &jump.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Release the Tensix backend — unpackers, packers, Matrix Unit, Vector Unit
    /// and the rest — from soft reset, leaving the five RISC-V cores alone.
    ///
    /// Idempotent, so a tile whose backend is already out of reset costs
    /// nothing after the first launch.
    pub fn release_tensix_backend(&mut self) -> Result<(), ttStatus> {
        if self.backend_released.contains(&self.tile) {
            return Ok(());
        }
        let current = self.read32(soft_reset_register())?;
        self.write32(
            soft_reset_register(),
            current & !Blackhole::BACKEND_RESET_MASK,
        )?;
        self.backend_released.push(self.tile);
        Ok(())
    }

    /// Wait until `predicate` accepts the word at `address`.
    ///
    /// On the simulator nothing happens outside [`Device::clock`], so the budget
    /// is simulated cycles. On silicon time passes by itself and the same number
    /// is a wall-clock deadline, floored at [`SILICON_MIN_WAIT`] (`tt-device`
    /// `core_control.rs:489-521`).
    #[cfg(feature = "firmware")]
    pub fn wait_for(
        &mut self,
        address: u64,
        mut predicate: impl FnMut(u32) -> bool,
    ) -> Result<u32, ttStatus> {
        let mut waited = 0u64;
        let started = std::time::Instant::now();
        let limit = std::time::Duration::from_nanos(budget()).max(SILICON_MIN_WAIT);
        loop {
            let value = self.read32(address)?;
            if predicate(value) {
                return Ok(value);
            }
            if value == status::PANICKED {
                let code = self.read32(mailbox::PANIC_CODE)?;
                let refused = ttStatus::TT_ERROR_FIRMWARE_PANIC;
                eprintln!(
                    "libskamandros: {refused}: tile ({}, {}) wrote PANICKED at {address:#x} with panic code {code}",
                    self.tile.x(),
                    self.tile.y()
                );
                return Err(refused);
            }
            let expired = if self.link.is_simulated() {
                waited >= budget()
            } else {
                let elapsed = started.elapsed();
                // tt-metal's cadence: tight for the first millisecond, then a
                // sleep between reads (`poll_until`, `utils.hpp:136-159`).
                if elapsed > POLL_BUSY_WINDOW {
                    std::thread::sleep(POLL_INTERVAL);
                }
                elapsed >= limit
            };
            if expired {
                // A timeout has to say what it was waiting on: the address is
                // the only thing that distinguishes a core that never left
                // reset from one blocked inside its program.
                let (x, y) = (self.tile.x(), self.tile.y());
                let status = ttStatus::TT_ERROR_FIRMWARE_TIMEOUT;
                self.wedged = true;
                eprintln!(
                    "libskamandros: {status}: no answer at {address:#x} on tile ({x}, {y}) after {limit:?}: the word is static at {value:#010x}"
                );
                self.note_stall(
                    "wait_for".into(),
                    Some(address),
                    Some(value),
                    self.launch_seq,
                    vec![("bound".into(), format!("{limit:?}"))],
                    &[],
                );
                if stall_dump_enabled() {
                    self.dump_stall("the word wait expired");
                }
                return Err(status);
            }
            self.clock(CYCLES_PER_POLL);
            waited += u64::from(CYCLES_PER_POLL);
        }
    }

    /// Stop every core this driver can start and clear the launch mailboxes it
    /// wrote, so a failed launch leaves nothing polling the L1 that the next
    /// launch rewrites.
    ///
    /// The failure path has no `ttReset`: this is the driver's own cleanup.
    /// Every step is attempted even if one fails, and the first failure is
    /// returned, so a wedged tile is reported rather than hidden.
    pub fn quiesce(&mut self) -> Result<(), ttStatus> {
        // The mailbox layout and the five cores are Blackhole's. A Quasar
        // bring-up starts no firmware and writes no mailbox, so there is
        // nothing held to release and nothing staged to invalidate.
        if self.arch != Architecture::Blackhole {
            return Ok(());
        }
        let mut first: Result<(), ttStatus> = Ok(());
        for i in 0..self.tiles.len() {
            let tile = self.tiles[i];
            self.select(tile);
            for core in [Core::B, Core::T0, Core::T1, Core::T2, Core::NC] {
                if let Err(e) = self.set_core_reset(core, true) {
                    first = first.and(Err(e));
                }
            }
            for mb in Self::launch_mailboxes() {
                // Generation first: a core released before the rest lands must
                // not run the named program with a stale start.
                for at in [
                    mb.generation(),
                    mb.program_addr(),
                    mb.program_len(),
                    mb.args(),
                    mb.ack(),
                    mb.result(),
                    mb.status(),
                    mb.panic_code(),
                ] {
                    if let Err(e) = self.write32(at, 0) {
                        first = first.and(Err(e));
                    }
                }
            }
        }
        // The executor on every tile is gone with the reset; the next launch
        // stages it again instead of waiting on a mailbox nobody will write.
        self.exec_started.clear();
        self.images = None;
        self.placed.clear();
        // What was staged is only valid until the cores are reset, and the
        // semaphores are no longer known to hold the setup program's values.
        self.staged.clear();
        self.configured.clear();
        self.installed = None;
        self.module_plan = None;
        // The core that consumed the ring is held in reset: the ring is gone,
        // and no slot it left pending will ever be acknowledged.
        self.installed_ring = None;
        first
    }

    /// The five launch mailboxes: RISCV B, NC and the three Tensix threads.
    fn launch_mailboxes() -> [mailbox::launch::Mailbox; 5] {
        [
            mailbox::launch::Mailbox::b(),
            mailbox::launch::Mailbox::nc(),
            mailbox::launch::Mailbox::of(0),
            mailbox::launch::Mailbox::of(1),
            mailbox::launch::Mailbox::of(2),
        ]
    }

    /// Boot the resident executors, once: all five, the way tt-metal starts a
    /// tile's firmware.
    ///
    /// The four subordinates are loaded while held; RISCV B is started and its
    /// executor invalidates every instruction cache before it publishes
    /// `RUNNING`, so the images are fetched through clean caches when the host
    /// then releases the other four (tt-metal: BRISC's mask store, then
    /// `deassert_all_reset`).
    ///
    /// The five images are written by the host on one tile only: the tile
    /// [`ImageCopy::source`] names, whose B is the grid's dispatcher. Its B
    /// copies them to every other tile over the NoC before this returns
    /// (`firmware/src/dispatch.rs`, `replicate_images`); a worker is released
    /// only after the source's B has published every write acknowledgement, so
    /// no launch ever sees a half-written image. That is tt-metal's install:
    /// the dispatcher core writes each worker's kernel binary, then a write
    /// barrier precedes the go signal
    /// (`tt_metal/impl/program/dispatch.cpp:1708-1785,2414-2417`,
    /// `tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:857-960`).
    pub fn start_executors(&mut self) -> Result<(), ttStatus> {
        // A build without the `firmware` feature carries no images to start,
        // so a launch in it is refused instead of leaving held cores behind.
        #[cfg(not(feature = "firmware"))]
        {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: this build has no `firmware` feature, so it carries no executor image to start on tile ({}, {})",
                self.tile.x(),
                self.tile.y()
            );
            return Err(status);
        }
        #[cfg(feature = "firmware")]
        {
            if self.exec_started.contains(&self.tile) {
                return Ok(());
            }
            let tile = self.tile;
            // Per-step timing of the boot path (`SKAM_LAUNCH_TIMING`). Every
            // phase is a no-op when it is off.
            use std::time::Instant;
            let mut last = crate::runtime::launch_timing_enabled().then(Instant::now);
            let mut phases: Vec<(&'static str, std::time::Duration)> = Vec::new();
            macro_rules! lap {
                ($name:expr) => {
                    if let Some(at) = last {
                        let now = Instant::now();
                        phases.push(($name, now - at));
                        last = Some(now);
                    }
                };
            }
            // Is this tile one the dispatcher copies to, and not the source
            // itself? Then its images are already in L1 (or about to be, and
            // this tile's cores are still held), and only the per-core reset
            // state is the host's to write.
            let replicated = self.images.as_ref().is_some_and(|copy| {
                copy.source != Some(tile) && copy.workers.iter().any(|w| *w == tile)
            });
            let source = self
                .images
                .as_ref()
                .is_some_and(|copy| copy.source == Some(tile));
            // NC cannot take a reset-PC override (ttsim refuses it), so its image
            // starts through a two-word jump at its reset PC, as every NC image
            // has since the mover.
            lap!("exec candidates");
            for &(core, image, at) in &EXEC_SUBORDINATES {
                if replicated {
                    // The bytes are the dispatcher's to place; the jump and the
                    // status word are the host's, as they are in tt-metal's
                    // `generate_risc_startup_addr` (`llrt/hal.cpp:126-149`).
                    if core == Core::NC {
                        self.hold_nc(at)?;
                    } else {
                        self.hold(core, at)?;
                    }
                } else if core == Core::NC {
                    self.load_held_nc(image, at)?;
                } else {
                    self.load_held(core, image, at)?;
                }
            }
            lap!("exec subordinate holds");
            if source {
                // The plan is in B's dump block before B is released: it reads
                // it once, copies, and publishes `IMAGES_READY`.
                self.stage_image_plan()?;
            } else {
                // A worker's dump block is not cleared by a boot; a plan word a
                // previous process left there must not make it copy anything.
                self.write32(u64::from(image_plan_at(0)), 0)?;
            }
            lap!("exec image plan");
            if replicated {
                self.hold(Core::B, tt_isa::arch::blackhole::dm::IMAGE_BASE)?;
                self.set_core_reset(Core::B, false)?;
            } else {
                self.load_and_start(Core::B, EXEC_B, tt_isa::arch::blackhole::dm::IMAGE_BASE)?;
            }
            lap!("exec B start");
            let mb = mailbox::launch::Mailbox::b();
            self.wait_for(mb.status(), |s| s == status::RUNNING)?;
            lap!("exec RUNNING wait");
            if source {
                // Every worker's image is complete, acknowledged by the NoC,
                // before any worker's cores are released below.
                self.await_images()?;
                self.clear_image_plan()?;
            }
            lap!("exec images await");
            // A previous process leaves programs named and generations set; a new
            // executor must not replay them.
            for mb in Self::launch_mailboxes() {
                self.clear_launch(mb)?;
            }
            lap!("exec mailbox clears");
            for &(core, _, _) in &EXEC_SUBORDINATES {
                self.set_core_reset(core, false)?;
            }
            lap!("exec subordinate release");
            // This boot cleared the tile's mailboxes behind the staging cache's
            // back.
            self.staged
                .retain(|&(x, y, _), _| (x, y) != (tile.x(), tile.y()));
            // The tile booted again, so nothing of a module is staged on it,
            // including the descriptor the launch messages were written beside.
            self.installed = None;
            self.module_plan = None;
            self.configured.retain(|t| *t != tile);
            self.exec_started.insert(self.tile);
            // The executors now stand where the movers were: a later bulk
            // transfer loads and starts them again.
            if self
                .movers
                .as_ref()
                .is_some_and(|movers| movers.tile == self.tile)
            {
                if let Some(movers) = self.movers.as_mut() {
                    movers.running = false;
                }
            }
            lap!("exec bookkeeping");
            if !phases.is_empty() {
                let total: std::time::Duration = phases.iter().map(|(_, phase)| *phase).sum();
                let mut line = format!(
                    "launch timing exec boot ({}, {}): {:.3} us total",
                    tile.x(),
                    tile.y(),
                    total.as_secs_f64() * 1.0e6
                );
                for (name, phase) in &phases {
                    line.push_str(&format!(", {name} {:.3} us", phase.as_secs_f64() * 1.0e6));
                }
                eprintln!("{line}");
            }
            Ok(())
        }
    }

    /// Record where the executor images will be written and which tiles their
    /// B is to copy them to. Called by `runtime::run_begin` before the tile
    /// loop; the host writes the bytes only on `source`.
    ///
    /// A tile whose executors already run keeps the images it has, so it is not
    /// copied to again.
    #[cfg(feature = "firmware")]
    pub(crate) fn note_executor_images(&mut self, source: NocCoord, workers: &[NocCoord]) {
        let workers: Vec<NocCoord> = workers
            .iter()
            .copied()
            .filter(|w| !self.exec_started.contains(w))
            .collect();
        // The dispatcher copies the images once, while it is being booted. A
        // source that is already running cannot be made to copy again (its boot
        // has passed `replicate_images`), so a tile booted later gets the bytes
        // from the host instead: the same images, no second boot protocol.
        if self.exec_started.contains(&source) {
            self.images = None;
            return;
        }
        self.images = Some(ImageCopy {
            source: Some(source),
            rects: worker_rectangles(&workers),
            workers,
        });
    }

    /// Stage the executor-image plan in B's dump block and clear the word B
    /// publishes when the copy is acknowledged.
    #[cfg(feature = "firmware")]
    fn stage_image_plan(&mut self) -> Result<(), ttStatus> {
        let copy = self.images.clone().ok_or_else(|| {
            let status = ttStatus::TT_ERROR_DEVICE;
            eprintln!("libskamandros: {status}: tile ({}, {}) is the executor-image source but no plan was noted", self.tile.x(), self.tile.y());
            status
        })?;
        let images = executor_images();
        let mut words: Vec<u32> = Vec::with_capacity(3 + 2 * images.len() + copy.rects.len());
        words.push(IMAGE_PLAN_MAGIC);
        words.push(copy.rects.len() as u32);
        words.push(images.len() as u32);
        for (at, len) in images {
            words.push(at);
            words.push(len);
        }
        for [x0, y0, x1, y1] in &copy.rects {
            // tt-metal's `NOC_MULTICAST_COORD`: far corner in the low half, near
            // corner in the high half (`noc/noc_parameters.h:348-350`).
            words.push(
                u32::from(*x1)
                    | (u32::from(*y1) << 6)
                    | (u32::from(*x0) << 12)
                    | (u32::from(*y0) << 18),
            );
        }
        // The plan and the cleared ready word are the host's last writes before
        // B is released; the barrier makes them the words B reads.
        self.write32(u64::from(image_ready_at()), 0)?;
        self.stage_words(u64::from(image_plan_at(0)), &words)?;
        self.l1_barrier()?;
        Ok(())
    }

    /// Wait for B's `IMAGES_READY` before any worker's cores are released.
    ///
    /// A panic during the copy must not look like a slow copy: B's own status
    /// word is polled beside the ready word, so the failure names its panic
    /// code instead of timing out at the ready word.
    #[cfg(feature = "firmware")]
    fn await_images(&mut self) -> Result<(), ttStatus> {
        let mb = mailbox::launch::Mailbox::b();
        let ready = u64::from(image_ready_at());
        let mut waited = 0u64;
        let started = std::time::Instant::now();
        let limit = std::time::Duration::from_nanos(budget()).max(SILICON_MIN_WAIT);
        loop {
            if self.read32(ready)? == IMAGE_READY_MAGIC {
                return Ok(());
            }
            let state = self.read32(mb.status())?;
            if state == status::PANICKED {
                let code = self.read32(mb.panic_code())?;
                let refused = ttStatus::TT_ERROR_FIRMWARE_PANIC;
                eprintln!(
                    "libskamandros: {refused}: the executor-image copy on tile ({}, {}) panicked with code {code}",
                    self.tile.x(),
                    self.tile.y()
                );
                return Err(refused);
            }
            let expired = if self.link.is_simulated() {
                waited >= budget()
            } else {
                let elapsed = started.elapsed();
                if elapsed > POLL_BUSY_WINDOW {
                    std::thread::sleep(POLL_INTERVAL);
                }
                elapsed >= limit
            };
            if expired {
                let (x, y) = (self.tile.x(), self.tile.y());
                let status = ttStatus::TT_ERROR_FIRMWARE_TIMEOUT;
                eprintln!(
                    "libskamandros: {status}: tile ({x}, {y}) did not acknowledge the executor-image copy after {limit:?} (its status is {state:#010x})"
                );
                return Err(status);
            }
            self.clock(CYCLES_PER_POLL);
            waited += u64::from(CYCLES_PER_POLL);
        }
    }

    /// Take the plan out of L1 once it has been copied, so a later boot of this
    /// B (after the movers) cannot replay a stale copy.
    #[cfg(feature = "firmware")]
    fn clear_image_plan(&mut self) -> Result<(), ttStatus> {
        let rects = self.images.as_ref().map_or(0, |copy| copy.rects.len());
        self.write32(u64::from(image_plan_at(0)), 0)?;
        self.forget_staged(u64::from(image_plan_at(0)), 4 * (3 + 10 + rects as u64));
        Ok(())
    }

    /// Forget that `tile` runs its executors: after this, the next launch
    /// stages and starts them again.
    ///
    /// The data movers replace `exec_b` and `exec_nc` on the tile, so whatever
    /// the executors had staged there is gone.
    pub(crate) fn forget_tile_firmware(&mut self, tile: NocCoord) {
        self.exec_started.retain(|t| *t != tile);
        self.configured.retain(|&t| t != tile);
        self.placed.retain(|&(t, _, _, _)| t != tile);
        let (x, y) = (tile.x(), tile.y());
        self.staged.retain(|&(sx, sy, _), _| (sx, sy) != (x, y));
        self.installed = None;
        self.module_plan = None;
    }

    /// Load NC's image at `at` and leave NC held, with the jump that starts it
    /// at its reset PC.
    #[cfg(feature = "firmware")]
    pub(crate) fn load_held_nc(&mut self, image: &[u8], at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.hold_nc(at)?;
        self.l1_write(at, image)
    }

    /// NC's reset state without its image: hold it and write the two-word jump
    /// at its reset PC. The bytes come from the dispatcher when this tile is a
    /// worker (`firmware/src/dispatch.rs`, `replicate_images`).
    #[cfg(feature = "firmware")]
    fn hold_nc(&mut self, at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.set_core_reset(Core::NC, true)?;
        let stub = tt_isa::arch::blackhole::dm::nc::stub(at);
        let words: Vec<u8> = stub.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.l1_write(tt_isa::arch::blackhole::dm::nc::STUB_AT, &words)?;
        Ok(())
    }

    /// Clear one launch message: the generation first, then the program and
    /// control words.
    #[cfg(feature = "firmware")]
    fn clear_launch(&mut self, mb: mailbox::launch::Mailbox) -> Result<(), ttStatus> {
        self.write32(mb.generation(), 0)?;
        for at in [
            mb.program_addr(),
            mb.program_len(),
            mb.args(),
            mb.enables(),
            mb.ack(),
            mb.result(),
            mb.status(),
            mb.panic_code(),
        ] {
            self.write32(at, 0)?;
        }
        Ok(())
    }

    /// Place `words` at `at` in the program cache, unless this device put the
    /// same words there already. The launch message names the address; it does
    /// not carry the program (tt-metal's `kernel_text_offset`).
    pub fn place(&mut self, at: u32, words: &[u32]) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        if words.is_empty() {
            let status = ttStatus::TT_ERROR_EMPTY_PROGRAM;
            eprintln!(
                "libskamandros: {status}: a program of no words was given to place at {at:#x}"
            );
            return Err(status);
        }
        if words.len() as u64 > u64::from(mailbox::MAX_WORDS) {
            let status = ttStatus::TT_ERROR_PROGRAM_TOO_LONG;
            eprintln!(
                "libskamandros: {status}: a program of {} words was given to place at {at:#x}, and a launch message names at most {}",
                words.len(),
                mailbox::MAX_WORDS
            );
            return Err(status);
        }
        // FNV-1a: enough to skip rewriting an unchanged program, not a
        // correctness check on the words.
        let hash = hash_words(words);
        let len = words.len() as u64;
        if self.placed.iter().any(|&(t, a, l, h)| {
            t.x() == self.tile.x() && t.y() == self.tile.y() && a == at && l == len && h == hash
        }) {
            return Ok(());
        }
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.l1_write(u64::from(at), &code)?;
        self.placed
            .retain(|&(t, a, _, _)| t.x() != self.tile.x() || t.y() != self.tile.y() || a != at);
        self.placed.push((self.tile, at, len, hash));
        Ok(())
    }

    /// Write a launch message without starting it: the text address, its length
    /// and the arguments base.
    ///
    /// The generation and `ACK` are not cleared here: the generation a launch
    /// writes is new, so a stale `ACK` can never equal it, and clearing it is a
    /// store nobody reads. A subordinate is named before the dispatcher writes
    /// the generation that starts it.
    pub fn prepare(
        &mut self,
        mb: mailbox::launch::Mailbox,
        text: u32,
        words: u32,
        args: u32,
    ) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        self.stage_words(mb.program_addr(), &[text])?;
        self.stage_words(mb.program_len(), &[words])?;
        self.stage_words(mb.args(), &[args])?;
        Ok(())
    }

    /// Start whatever launch message `mb` holds with a fresh generation, and
    /// return it. Device-wide and monotonic, so a core never sees a value equal
    /// to the one it last ran.
    pub fn start(&mut self, mb: mailbox::launch::Mailbox) -> Result<u32, ttStatus> {
        self.refuse_if_wedged()?;
        let generation = self.next_generation();
        // One store: the generation is the word the core polls, and it is new,
        // so it cannot be mistaken for the run before it.
        self.write32(mb.generation(), generation)?;
        Ok(generation)
    }

    /// The next device-wide generation, without writing it anywhere: a ring
    /// launch's generation is written to the slot's own word, not to B's
    /// mailbox.
    pub fn next_generation(&mut self) -> u32 {
        self.launch_seq = next_generation_from(self.launch_seq);
        self.launch_seq
    }

    /// Raise the generation counter to at least `seen`, so the next generation
    /// is above a word a previous process left in L1.
    ///
    /// A ring's slots are no longer zeroed at install; the one value a stale
    /// word could stand in for is its done word, which the host awaits. A
    /// generation above every stale done word makes that await unable to pass
    /// early (`runtime::run_begin` reads them on the dispatcher).
    pub fn seed_generation(&mut self, seen: u32) {
        self.launch_seq = seed_floor(self.launch_seq, seen);
    }

    /// The next ring slot a launch of the installed module fills.
    pub fn ring_head(&self) -> u32 {
        self.ring_head
    }

    /// Move the ring's head past `slots` filled slots.
    pub fn advance_ring(&mut self, slots: u32) {
        self.ring_head = self.ring_head.wrapping_add(slots);
    }

    /// Forget the ring's position: the next installation starts at slot 0.
    pub fn reset_ring(&mut self) {
        self.ring_head = 0;
        self.root_plan = None;
        self.ring_filled.clear();
        self.ring_acked.clear();
    }

    /// The grid whose worker list and fan-out rectangles are staged.
    pub fn root_plan(&self) -> Option<[u32; 2]> {
        self.root_plan
    }

    /// Record that the worker list and rectangles for `grid` are staged on the
    /// dispatcher; a later launch of the same grid need not write them again.
    pub fn note_root_plan(&mut self, grid: [u32; 2]) {
        self.root_plan = Some(grid);
    }

    /// Record that `slot` now holds `generation`, written by this host.
    pub fn note_slot_filled(&mut self, slot: u32, generation: u32) {
        let slot = slot as usize;
        if self.ring_filled.len() <= slot {
            self.ring_filled.resize(slot + 1, 0);
            self.ring_acked.resize(slot + 1, 0);
        }
        self.ring_filled[slot] = generation;
    }

    /// The generation a filled ring slot still has in flight, if any: the host
    /// filled it and has not yet seen the consumer's acknowledgement. `None`
    /// is a free slot, so the reuse check needs no device access.
    pub fn unacked_slot(&self, slot: u32) -> Option<u32> {
        let slot = slot as usize;
        let filled = *self.ring_filled.get(slot)?;
        if filled != 0 && self.ring_acked.get(slot).copied() != Some(filled) {
            Some(filled)
        } else {
            None
        }
    }

    /// Record that the consumer acknowledged `generation` in `slot`.
    pub fn note_slot_acked(&mut self, slot: u32, generation: u32) {
        let slot = slot as usize;
        if self.ring_acked.len() <= slot {
            self.ring_acked.resize(slot + 1, 0);
        }
        self.ring_acked[slot] = generation;
    }

    /// Write one launch message and start it: the text address, its length, the
    /// arguments base, which processors it enables, then a fresh generation.
    /// Only RISCV B's enables word is read, because B dispatches to the rest.
    pub fn launch(
        &mut self,
        mb: mailbox::launch::Mailbox,
        text: u32,
        words: u32,
        args: u32,
        enables: u32,
    ) -> Result<u32, ttStatus> {
        self.prepare(mb, text, words, args)?;
        self.stage_words(mb.enables(), &[enables])?;
        self.start(mb)
    }

    /// Wait for a launch's `ACK`, or report its panic or a timeout.
    ///
    /// The budget is simulated cycles on the simulator and wall clock on silicon,
    /// as [`Device::wait_for`] describes.
    pub fn await_launch(
        &mut self,
        mb: mailbox::launch::Mailbox,
        generation: u32,
    ) -> Result<(), ttStatus> {
        self.await_word(mb, mb.ack(), generation, None)
    }

    /// Wait for a ring slot's done word, or report the dispatcher's panic or a
    /// timeout. Same budget and panic path as [`Device::await_launch`].
    pub fn await_done(
        &mut self,
        mb: mailbox::launch::Mailbox,
        at: u32,
        generation: u32,
        slot_after: Option<u32>,
    ) -> Result<(), ttStatus> {
        self.await_word(mb, u64::from(at), generation, slot_after)
    }

    /// Record a stall in the persistent marker, before its error returns.
    ///
    /// The marker outlives this process on purpose: an in-process stderr line
    /// dies with the shell that ran it, and the next lane then launches into a
    /// wedged board and reads its own timeout as a body defect (
    /// `56b85ee7`). Cleared only by `skam card-clear`, after the
    /// board was reset; this method never clears and never resets.
    ///
    /// Simulated devices do not mark: a simulator deadline is not a card wedge,
    /// and a marker would refuse the real card for a run that never touched it.
    fn note_stall(
        &self,
        wait: String,
        word: Option<u64>,
        value: Option<u32>,
        generation: u32,
        detail: Vec<(String, String)>,
        samples: &[u32],
    ) {
        if self.link.is_simulated() {
            return;
        }
        let start = samples.len().saturating_sub(crate::card_state::SAMPLES);
        let element = crate::card_state::WedgeStatus {
            wait,
            word,
            value,
            generation,
            tile: (self.tile.x(), self.tile.y()),
            program: self.installed,
            detail,
            samples: samples[start..].to_vec(),
        };
        let state = crate::card_state::State::resolve();
        match state.write_wedge(&element) {
            Ok(path) => eprintln!(
                "libskamandros: the wedge is recorded at {}: the next open refuses this card until the board is reset and clears it with `skam card-clear`",
                path.display()
            ),
            Err(_) => eprintln!(
                "libskamandros: TT_ERROR_DEVICE: the wedge marker in {} could not be written; the card is still wedged and this run only reports it",
                state.dir().display()
            ),
        }
    }

    /// Name a stall's class, on the stall path only.
    ///
    /// Two questions, both cheap (one lock and a few words a tile, once, after
    /// the five-second bound has already fired):
    ///
    /// - **Which launch was being awaited.** The last few entries of the
    ///   process's launch trail ([`launch_trail`]): sequence number, module
    ///   hash, grid and ring slot. The stall report otherwise names only the
    ///   tile and the generation, and the generation is a seed from leftover
    ///   done words, so it identifies nothing.
    /// - **Whether the generation reached the grid.** Every tile's B mailbox
    ///   holds the last generation delivered to it — the host writes the
    ///   dispatcher's, and `dispatch::fan_out` copies the dispatcher's own word
    ///   to every worker (`firmware/src/dispatch.rs:1119`) — so a worker still
    ///   behind the awaited generation never got this launch, which is the
    ///   launch/install class, while a grid that all carries it is a body stuck
    ///   after it started.
    fn stall_class(&mut self, generation: u32) -> Vec<(String, String)> {
        let mut detail = Vec::new();
        let trail = launch_trail();
        for record in trail.iter().rev().take(4) {
            eprintln!(
                "SKAM_STALL launch #{} module {:#x} grid {}x{} tile ({}, {}) slot {} generation {} reuse {}",
                record.seq,
                record.module,
                record.grid[0],
                record.grid[1],
                record.tile.0,
                record.tile.1,
                record.slot,
                record.generation,
                record.reuse,
            );
        }
        if let Some(last) = trail.last() {
            detail.push((
                "launch".into(),
                format!(
                    "#{} module {:#x} grid {}x{} slot {} reuse {}",
                    last.seq, last.module, last.grid[0], last.grid[1], last.slot, last.reuse
                ),
            ));
            detail.push(("awaited generation".into(), generation.to_string()));
        }
        let previous = self.tile;
        // Only the tiles this launch fans out to: the device's Tensix tiles
        // inside the launch's grid rectangle, whose corner is the dispatcher.
        // Counting every tile of the device (an earlier version did) reports
        // the rows the launch never names as "behind".
        let (origin, extent) = match trail.last() {
            Some(record) => (record.tile, record.grid),
            None => ((0, 0), [0, 0]),
        };
        let tiles: Vec<NocCoord> = self
            .tiles
            .iter()
            .copied()
            .filter(|tile| {
                tile.x() >= origin.0
                    && u32::from(tile.x()) < u32::from(origin.0) + extent[0]
                    && tile.y() >= origin.1
                    && u32::from(tile.y()) < u32::from(origin.1) + extent[1]
            })
            .collect();
        let expected = tiles.len();
        let mut on = 0usize;
        let mut behind: Vec<String> = Vec::new();
        let mut panicked: Vec<String> = Vec::new();
        for tile in tiles {
            self.select(tile);
            let mb = mailbox::launch::Mailbox::b();
            let (Ok(reached), Ok(state), Ok(panic)) = (
                self.read32(mb.generation()),
                self.read32(mb.status()),
                self.read32(mb.panic_code()),
            ) else {
                eprintln!(
                    "SKAM_STALL tile ({}, {}) B: generation/status unreadable",
                    tile.x(),
                    tile.y()
                );
                continue;
            };
            if reached == generation {
                on += 1;
            } else {
                behind.push(format!("({},{}) gen{reached}", tile.x(), tile.y()));
            }
            if state == status::PANICKED {
                panicked.push(format!("({},{})panic{panic}", tile.x(), tile.y()));
            }
            // Each Tensix role's program identity: the address and length its
            // launch message carries and the first word at that address. A role
            // that finished without doing any of the body's work (status DONE
            // with the cbs untouched) looks the same as one that ran it, unless
            // the word it was told to run is read: this is that word.
            let mut programs = String::new();
            for role in 0..3u32 {
                let role_mb = mailbox::launch::Mailbox::of(role);
                let at = self.read32(role_mb.program_addr()).unwrap_or(0);
                let len = self.read32(role_mb.program_len()).unwrap_or(0);
                let word = self.read32(u64::from(at)).unwrap_or(0);
                programs.push_str(&format!(
                    " T{role} prog {at:#x}/{len} w0 {word:#010x} args {:#x}",
                    self.read32(role_mb.args()).unwrap_or(0)
                ));
            }
            eprintln!(
                "SKAM_STALL tile ({}, {}) B [gen {reached} status {state:#010x} panic {panic}] {}{programs}",
                tile.x(),
                tile.y(),
                if reached == generation {
                    "on this generation"
                } else {
                    "behind"
                }
            );
        }
        self.select(previous);
        eprintln!(
            "SKAM_STALL class: launch #{} module {:#x} grid {}x{} at ({}, {}): {} of {} tiles carry generation {generation}; behind: {}; panicked: {}",
            trail.last().map(|r| r.seq).unwrap_or(0),
            trail.last().map(|r| r.module).unwrap_or(0),
            extent[0],
            extent[1],
            origin.0,
            origin.1,
            on,
            expected,
            if behind.is_empty() {
                "none".to_string()
            } else {
                behind.join(" ")
            },
            if panicked.is_empty() {
                "none".to_string()
            } else {
                panicked.join(" ")
            },
        );
        detail.push((
            "tiles on this generation".into(),
            format!("{on} of {expected}"),
        ));
        detail.push((
            "tiles behind".into(),
            if behind.is_empty() {
                "none".into()
            } else {
                behind.join(" ")
            },
        ));
        detail.push((
            "panicked".into(),
            if panicked.is_empty() {
                "none".into()
            } else {
                panicked.join(" ")
            },
        ));
        detail
    }

    /// The launch's progress, the sum of every tile's [`PROGRESS`] counter.
    ///
    /// Every role bumps its tile's counter at each cb page circular-buffer operation
    /// (`riscv::cb::push_back`/`pop_front`), so any tile still working moves the
    /// sum: a waiting dispatcher whose workers are moving pages still counts as
    /// progress. A tile whose word cannot be read contributes nothing — the
    /// counter is evidence for the timeout message, never the thing waited for,
    /// and a refused read must not itself look like a stall.
    ///
    /// Called only when the inner bound expires, once per [`STALL_PROGRESS_TIMEOUT`],
    /// so the `tiles.len` window retargets it costs are not on the poll path.
    fn launch_progress(&mut self) -> u64 {
        let previous = self.tile;
        let tiles = self.tiles.clone();
        let mut sum = 0u64;
        for tile in tiles {
            self.select(tile);
            if let Ok(value) = self.read32(PROGRESS) {
                sum += u64::from(value);
            }
        }
        self.select(previous);
        sum
    }

    /// Wait for `at` to read `generation`, or for the tile to panic, or for the
    /// budget to expire.
    ///
    /// Two bounds: [`STALL_PROGRESS_TIMEOUT`] of a [`PROGRESS`] counter that
    /// does not move names the stall, and [`SILICON_LAUNCH_TIMEOUT`] stays the
    /// outer backstop for a launch that keeps inching forward (a ring replay, or
    /// a stream so slow that each page crosses the inner bound).
    pub fn await_word(
        &mut self,
        mb: mailbox::launch::Mailbox,
        at: u64,
        generation: u32,
        slot_after: Option<u32>,
    ) -> Result<(), ttStatus> {
        let mut waited = 0u64;
        let started = std::time::Instant::now();
        // A launch's bound is its own: see `SILICON_LAUNCH_TIMEOUT`, and
        // `SKAM_LAUNCH_TIMEOUT_MS` for a diagnostic run.
        let limit = std::time::Duration::from_nanos(budget()).max(launch_timeout());
        // Never inner > outer: the named stall has to be the error that comes
        // back when a diagnostic run has shortened the outer bound to fit a
        // harness cap.
        let inner = STALL_PROGRESS_TIMEOUT.min(limit);
        // Progress is only sampled on silicon: the simulator's device time
        // advances only through `clock`, so its launch bound is already a cycle
        // budget and the host could not tell a working sim role from a stuck
        // one by a wall clock. The sim keeps the outer bound alone.
        let sampled = !self.link.is_simulated();
        // Every sample is the grid-wide sum of `PROGRESS`, and the window keeps
        // the last [`crate::card_state::SAMPLES`] of them for the wedge marker: at
        // `STALL_SAMPLE_INTERVAL` that is eight seconds of history, the stretch
        // before a stall. A stalled launch is named once the sum has stood still
        // for `inner`, so the first sample costs one window, not two.
        let mut samples: Vec<u32> = Vec::new();
        let mut progress: Option<u64> = None;
        let mut stalled = std::time::Duration::ZERO;
        let mut sample_at = std::time::Instant::now();
        // Asked once: the loop runs per poll and must stay two reads.
        let debug = crate::runtime::debug_enabled();
        loop {
            let word = self.read32_poll(at)?;
            if word == generation {
                return Ok(());
            }
            // The lost-done class: B consumes a ring slot by
            // advancing its read pointer before the generation runs, and
            // publishes `done = generation` at the end. If the read pointer has
            // already moved past the slot while its done word still holds a
            // different (nonzero) generation, the generation was consumed and
            // never completed: refuse at once, naming the slot pair, instead of
            // waiting the whole outer bound for a word that cannot change.
            // `word` is this poll's read; re-reading the same word would only
            // add a round trip.
            if let Some(expected) = slot_after {
                let held = word;
                if held != 0 && held != generation {
                    // Words 253/254 of B's dump block: the host's write pointer
                    // and B's read pointer (`firmware/src/dispatch.rs`).
                    // Through the poll window: this runs on every wait poll
                    // while the previous slot's done word is still there, and
                    // a main-window read here would flip the record window to
                    // read configuration for the next launch's record.
                    let wptr =
                        self.read32_poll(mailbox::launch::Mailbox::b().dump_offset(15, 13))?;
                    let rptr =
                        self.read32_poll(mailbox::launch::Mailbox::b().dump_offset(15, 14))?;
                    let past = rptr.wrapping_sub(expected);
                    if past != 0 && past < 0x8000_0000 {
                        let phase = self
                            .read32(
                                tt_isa::arch::blackhole::dm::Mover::B
                                    .at(tt_isa::arch::blackhole::dm::PHASE),
                            )
                            .unwrap_or(0);
                        let refused = ttStatus::TT_ERROR_PROGRAM_REFUSED;
                        eprintln!(
                            "libskamandros: {refused}: tile ({}, {}) ring slot done word {at:#x} holds generation {held}, not the awaited {generation}; B's read pointer {rptr} has passed the slot (write pointer {wptr}, phase {phase}) — the generation was consumed and its done word never written",
                            self.tile.x(),
                            self.tile.y()
                        );
                        self.note_stall(
                            "ring done word lost: rptr passed the slot".into(),
                            Some(at),
                            Some(held),
                            generation,
                            vec![
                                ("read pointer".into(), rptr.to_string()),
                                ("write pointer".into(), wptr.to_string()),
                                ("phase".into(), phase.to_string()),
                            ],
                            &[],
                        );
                        return Err(refused);
                    }
                }
            }
            if self.read32_poll(mb.status())? == status::PANICKED {
                let code = self.read32(mb.panic_code())?;
                let refused = ttStatus::TT_ERROR_PROGRAM_REFUSED;
                eprintln!(
                    "libskamandros: {refused}: tile ({}, {}) wrote PANICKED while the launch waited for generation {generation}, with panic code {code}",
                    self.tile.x(),
                    self.tile.y()
                );
                self.report_panic(mb);
                return Err(refused);
            }
            let elapsed = started.elapsed();
            // As in `wait_for`: tt-metal's busy window, then its interval.
            if !self.link.is_simulated() && elapsed > POLL_BUSY_WINDOW {
                std::thread::sleep(POLL_INTERVAL);
            }
            if sampled && sample_at.elapsed() >= STALL_SAMPLE_INTERVAL {
                sample_at = std::time::Instant::now();
                let now = self.launch_progress();
                if samples.len() == crate::card_state::SAMPLES {
                    samples.remove(0);
                }
                samples.push(now as u32);
                if progress == Some(now) {
                    stalled += STALL_SAMPLE_INTERVAL;
                } else {
                    progress = Some(now);
                    stalled = std::time::Duration::ZERO;
                }
                if stalled >= inner {
                    let refused = ttStatus::TT_ERROR_FIRMWARE_TIMEOUT;
                    let held = self.read32(at)?;
                    let state = self.read32(mb.status())?;
                    let panic = self.read32(mb.panic_code())?;
                    let phase = self
                        .read32(
                            tt_isa::arch::blackhole::dm::Mover::B
                                .at(tt_isa::arch::blackhole::dm::PHASE),
                        )
                        .unwrap_or(0);
                    self.wedged = true;
                    eprintln!(
                        "libskamandros: {refused}: tile ({}, {}) generation {generation} made no progress for {stalled:?}: {at:#x} is static at {held:#010x}, status {state:#010x} panic {panic}, B phase {phase}, progress counter {now:#010x} unmoved (samples every {STALL_SAMPLE_INTERVAL:?}); the outer bound is {limit:?}",
                        self.tile.x(),
                        self.tile.y()
                    );
                    // The marker first, then the dump and the error: a process
                    // killed between them still leaves the wedge on disk.
                    // The dataflow words, so the marker separates the two
                    // classes it otherwise cannot: `ROLE_PROGRESS` is the last
                    // batch each Tensors role retired and `WAIT_REASON` is the
                    // word written before a wait and cleared when it ends
                    // (`firmware/src/dataflow.rs`). A role that never started
                    // leaves its batch at 0 with reason 0; a role waiting on a
                    // peer names the wait. Seven reads on the stall path, none
                    // on the poll path.
                    let mover_wait =
                        match self.read32(tt_isa::arch::blackhole::dataflow::WAIT_REASON) {
                            Ok(word) => format!("{word:#x}"),
                            Err(_) => "?".into(),
                        };
                    // The trail and the per-tile generation: which launch this
                    // is, and whether it ever reached the grid.
                    let mut class = self.stall_class(generation);
                    let mut roles = String::new();
                    for role in 0..3u64 {
                        let batch = match self
                            .read32(tt_isa::arch::blackhole::dataflow::ROLE_PROGRESS + role * 4)
                        {
                            Ok(word) => format!("{word:#x}"),
                            Err(_) => "?".into(),
                        };
                        let wait = match self
                            .read32(tt_isa::arch::blackhole::dataflow::WAIT_REASON + (role + 1) * 4)
                        {
                            Ok(word) => format!("{word:#x}"),
                            Err(_) => "?".into(),
                        };
                        roles.push_str(&format!("T{role} {batch}/{wait} "));
                    }
                    self.note_stall(
                        "await_word (ack or ring done)".into(),
                        Some(at),
                        Some(held),
                        generation,
                        vec![
                            ("status".into(), format!("{state:#010x}")),
                            ("panic".into(), panic.to_string()),
                            ("phase".into(), phase.to_string()),
                            ("progress".into(), format!("{now:#010x}")),
                            ("outer".into(), format!("{limit:?}")),
                            ("mover wait".into(), mover_wait),
                            ("roles (batch/wait)".into(), roles.trim_end().to_string()),
                        ]
                        .into_iter()
                        .chain(class.drain(..))
                        .collect::<Vec<_>>(),
                        &samples,
                    );
                    if stall_dump_enabled() {
                        self.dump_stall("the launch wait made no progress");
                    }
                    return Err(refused);
                }
            }
            let expired = if self.link.is_simulated() {
                waited >= budget()
            } else {
                elapsed >= limit
            };
            if expired {
                if debug {
                    eprintln!(
                        "libskamandros: tile ({}, {}) launch timeout: gen {} ack {} status {} \
                         program {:#x} len {} args {:#x} enables {:#x} desc {:#x?}",
                        self.tile.x(),
                        self.tile.y(),
                        self.read32(mb.generation())?,
                        self.read32(mb.ack())?,
                        self.read32(mb.status())?,
                        self.read32(mb.program_addr())?,
                        self.read32(mb.program_len())?,
                        self.read32(mb.args())?,
                        self.read32(mb.enables())?,
                        {
                            let mut d = [0u32; 4];
                            for (k, w) in d.iter_mut().enumerate() {
                                *w = self.read32(mb.dump_offset(0, k as u32))?;
                            }
                            d
                        }
                    );
                    for other in Self::launch_mailboxes() {
                        eprintln!(
                            "  mailbox {:#x}: gen {} ack {} status {:#x} panic {}",
                            other.generation(),
                            self.read32(other.generation())?,
                            self.read32(other.ack())?,
                            self.read32(other.status())?,
                            self.read32(other.panic_code())?,
                        );
                    }
                    // The mover's mailbox, read as the same words its image
                    // uses: a heartbeat that advances while the launch waits
                    // means B is still running the mover, not the executor, and
                    // no generation will ever find it. The reset vectors show
                    // whether the loader's `jal` and the image are where the
                    // host put them.
                    let beat =
                        tt_isa::arch::blackhole::dm::MAILBOX_BASE + mailbox::offset::HEARTBEAT;
                    let first = self.read32(beat)?;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    let second = self.read32(beat)?;
                    eprintln!(
                        "  mover B: status {:#x} heartbeat {first} then {second} error {} cap {}",
                        self.read32(tt_isa::arch::blackhole::dm::MAILBOX_BASE)?,
                        self.read32(tt_isa::arch::blackhole::dm::ERROR)?,
                        self.read32(tt_isa::arch::blackhole::dm::IN_FLIGHT_CAP)?,
                    );
                    let head = u64::from(self.read32(mb.program_addr())?);
                    eprintln!(
                        "  reset vector at 0: {:#010x} {:#010x}; program head at {head:#x}: {:#010x} {:#010x}",
                        self.read32(0)?,
                        self.read32(4)?,
                        self.read32(head)?,
                        self.read32(head + 4)?,
                    );
                    let iface = self.iface_at;
                    if iface != 0 {
                        for cb in 0..crate::riscv::cb::COUNT {
                            let at = u64::from(iface) + u64::from(cb * crate::riscv::cb::STRIDE);
                            let num_pages = self.read32(at + 12)?;
                            if num_pages == 0 {
                                continue;
                            }
                            let counters = self.read32(at + 24)?;
                            let (acked, received) = (counters & 0xFFFF, counters >> 16);
                            eprintln!(
                                "  cb {cb}: pages {num_pages} rd {} wr {} acked {acked} received {received}",
                                self.read32(at + 16)?,
                                self.read32(at + 20)?,
                            );
                        }
                    }
                    // Every word the roles read, as they read it: the live CB
                    // interface (eight words an entry) and the descriptor block
                    // B installs it from, plus the Sync-Unit semaphores the
                    // semaphores wait on. A semaphore waiting for a token that was never
                    // posted shows here as a zero counter.
                    if iface != 0 {
                        let mut raw = Vec::new();
                        for k in 0..64u64 {
                            raw.push(self.read32(u64::from(iface) + 4 * k)?);
                        }
                        eprintln!("  iface {iface:#x} words 0..64: {raw:#010x?}");
                        // The pristine copy the firmware installs that table
                        // from; if this is right and `iface` is not, the copy
                        // is where to look.
                        let pristine = u64::from(iface)
                            + u64::from(crate::riscv::cb::COUNT * crate::riscv::cb::STRIDE);
                        let mut raw = Vec::new();
                        for k in 0..64u64 {
                            raw.push(self.read32(pristine + 4 * k)?);
                        }
                        eprintln!("  pristine {pristine:#x} words 0..64: {raw:#010x?}");
                    }
                    {
                        let mut desc = Vec::new();
                        for k in 0..16u32 {
                            desc.push(self.read32(mb.dump_offset(0, k))?);
                        }
                        eprintln!("  desc words 0..16: {desc:#010x?}");
                    }
                    {
                        let sem_base = match <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::SPECIALS {
                            tt_isa::arch::Specials::Blackhole(s) => s.semaphore_access,
                            tt_isa::arch::Specials::Quasar => 0,
                        };
                        let mut sems = Vec::new();
                        for k in 0..8u64 {
                            if sem_base == 0 {
                                break;
                            }
                            sems.push(self.read32(sem_base + 4 * k).unwrap_or(0xdead_beef));
                        }
                        eprintln!("  semaphores 0..8 at {sem_base:#x}: {sems:#010x?}");
                    }
                    self.report_niu_counters();
                }
                let status = ttStatus::TT_ERROR_FIRMWARE_TIMEOUT;
                self.wedged = true;
                let held = self.read32(at)?;
                let state = self.read32(mb.status())?;
                let panic = self.read32(mb.panic_code())?;
                // The simulator does not expire on a wall clock: its wait ends
                // when `waited` (512 simulated cycles per poll) reaches
                // [`BUDGET`]. Saying "the outer bound 60s" there is wrong in the
                // one way that matters — a body whose simulated work exceeds
                // the budget is reported as a wedge, and has been read as one
                // (`tests/conv_taps.md`: a 320-page stream of 64
                // publishes a page, `0x4070c`, tile (1,2), that runs and
                // verifies when `BUDGET` is raised). Name the budget instead.
                let expiry = classify_expiry(held, state);
                if self.link.is_simulated() {
                    eprintln!(
                        "libskamandros: {status}: tile ({}, {}) did not acknowledge generation {generation} at {at:#x} within the simulator's {} simulated-cycle launch budget: the word is static at {held:#010x}, status {state:#010x} panic {panic}; {}",
                        self.tile.x(),
                        self.tile.y(),
                        budget(),
                        expiry.why()
                    );
                } else {
                    eprintln!(
                        "libskamandros: {status}: tile ({}, {}) did not acknowledge generation {generation} at {at:#x} within the outer bound {limit:?}: the word is static at {held:#010x}, status {state:#010x} panic {panic}; {}",
                        self.tile.x(),
                        self.tile.y(),
                        expiry.why()
                    );
                }
                self.note_stall(
                    "await_word (outer bound)".into(),
                    Some(at),
                    Some(held),
                    generation,
                    vec![
                        ("status".into(), format!("{state:#010x}")),
                        ("panic".into(), panic.to_string()),
                        ("outer".into(), format!("{limit:?}")),
                    ],
                    &samples,
                );
                if stall_dump_enabled() {
                    self.dump_stall("the launch wait exhausted its outer bound");
                }
                return Err(status);
            }
            self.clock(CYCLES_PER_POLL);
            waited += u64::from(CYCLES_PER_POLL);
        }
    }

    /// The mover's NIU counters, as the timeout dump reads them.
    ///
    /// The writer's completion is a counter comparison, so a stuck launch has
    /// to say which counter stood where. `s5` (the software count) is a
    /// register; `WR_ACK_RECEIVED` and the per-ID levels are the hardware
    /// side. Both NIUs are printed because the reader (Noc 0) and the writer
    /// (Noc 1) use different instances.
    fn report_niu_counters(&mut self) {
        use tt_isa::arch::blackhole::noc::niu;
        let reqs = niu::reqs_outstanding(crate::mover::TXN);
        // `NIU_MST_WRITE_REQS_OUTGOING_ID(id)`, the source-read level.
        let outgoing = 0x0200 + (32 + crate::mover::TXN.index() as u64) * 4;
        for (name, base) in [("Noc0", niu::NOC0_BASE), ("Noc1", niu::NOC1_BASE)] {
            let acked = self.read32(base + niu::WR_ACK_RECEIVED);
            let rd = self.read32(base + niu::RD_RESP_RECEIVED);
            let out = self.read32(base + reqs);
            let going = self.read32(base + outgoing);
            match (acked, rd, out, going) {
                (Ok(acked), Ok(rd), Ok(out), Ok(going)) => eprintln!(
                    "  {name} at {base:#x}: wr_ack {acked} rd_resp {rd} reqs_outstanding({}) {} outgoing {}",
                    crate::mover::TXN.index(),
                    out & 0xFF,
                    going & 0xFF,
                ),
                _ => eprintln!(
                    "  {name} at {base:#x}: counters could not be read: {acked:?} {rd:?} {out:?} {going:?}"
                ),
            }
        }
    }

    /// A stalled device's state, on stderr (`SKAM_STALL_DUMP=1`, read when a
    /// wait times out instead of returning the bare timeout line).
    ///
    /// The shape is metalium-rs's `DataMover::dump_stall`
    /// (`tt-kernels/src/dm.rs:1058-1130`): every word is read through
    /// [`Device::read32`], the same safe MMIO path the driver uses, and a word
    /// that cannot be read prints `?` rather than ending the dump. Unlike that
    /// dump, which prints the one stalled tile, this walks every tile: a wedge
    /// is as often a worker that never reported as the dispatcher that waited.
    ///
    /// Per tile:
    /// - the five launch mailboxes -- B, NC and the three Tensors threads -- as
    ///   `[gen ack status panic]`;
    /// - RISCV B's descriptor block: the fan-out words 0..24, the completion
    ///   counter (248) the dispatcher bumps per worker, and the ring pointers
    ///   (253 write, 254 read);
    /// - both movers' queue/descriptor words (`SEQ`, `DONE`, `ERROR`, `OP`,
    ///   `L1_ADDR`, `LEN`, `QUEUE_HEAD`, `QUEUE_DONE`, `QUEUE_ERROR`,
    ///   `QUEUE_ERROR_AT`, `TRACE_PROGRESS`) and the barrier words;
    /// - the two NIUs' cumulative write-ack and read-response counters;
    /// - on the tile the wait was on, every non-empty CB's `pages`, `acked`
    ///   and `received` counters, the circular-buffer operation that a role can be stuck on.
    ///
    /// The CB table is the only expensive part (three reads a CB over 192
    /// entries), so it stays on the wait's own tile; the rest is cheap.
    fn dump_stall(&mut self, why: &str) {
        if self.arch != Architecture::Blackhole {
            eprintln!(
                "SKAM_STALL {why}: the mailbox, mover and barrier words are Blackhole's, and this device is {}",
                self.arch.name()
            );
            return;
        }
        let waited_at = self.tile;
        let tiles = self.tiles.clone();
        eprintln!(
            "SKAM_STALL {why}: tile ({}, {}) was waiting; every tile's state follows, read through read32",
            waited_at.x(),
            waited_at.y()
        );
        for tile in tiles {
            self.select(tile);
            let roles: Vec<String> = [
                ("B", mailbox::launch::Mailbox::b()),
                ("NC", mailbox::launch::Mailbox::nc()),
                ("T0", mailbox::launch::Mailbox::of(0)),
                ("T1", mailbox::launch::Mailbox::of(1)),
                ("T2", mailbox::launch::Mailbox::of(2)),
            ]
            .into_iter()
            .map(|(name, mb)| {
                format!(
                    "{name} [{} {} {} {}]",
                    stall_word(self, mb.generation()),
                    stall_word(self, mb.ack()),
                    stall_word(self, mb.status()),
                    stall_word(self, mb.panic_code()),
                )
            })
            .collect();
            eprintln!(
                "SKAM_STALL tile ({}, {}) roles [gen ack status panic]: {}",
                tile.x(),
                tile.y(),
                roles.join(" ")
            );
            // B's descriptor block: the fan-out header and the words the
            // dispatcher's own loop reads, then the three tail words by name.
            let words: Vec<String> = (0..25)
                .map(|k| stall_word(self, descriptor_word(k)))
                .collect();
            eprintln!(
                "SKAM_STALL tile ({}, {}) B descriptor w0..w24: [{}]; completion(248) {} ring_wptr(253) {} ring_rptr(254) {}",
                tile.x(),
                tile.y(),
                words.join(" "),
                stall_word(self, descriptor_word(248)),
                stall_word(self, descriptor_word(253)),
                stall_word(self, descriptor_word(254)),
            );
            let queue_words = [
                ("seq", tt_isa::arch::blackhole::dm::SEQ),
                ("done", tt_isa::arch::blackhole::dm::DONE),
                ("error", tt_isa::arch::blackhole::dm::ERROR),
                ("op", tt_isa::arch::blackhole::dm::OP),
                ("l1_addr", tt_isa::arch::blackhole::dm::L1_ADDR),
                ("len", tt_isa::arch::blackhole::dm::LEN),
                ("qhead", tt_isa::arch::blackhole::dm::QUEUE_HEAD),
                ("qdone", tt_isa::arch::blackhole::dm::QUEUE_DONE),
                ("qerror", tt_isa::arch::blackhole::dm::QUEUE_ERROR),
                ("qerror_at", tt_isa::arch::blackhole::dm::QUEUE_ERROR_AT),
                ("progress", tt_isa::arch::blackhole::dm::TRACE_PROGRESS),
            ];
            for (name, mover) in [
                ("B", tt_isa::arch::blackhole::dm::Mover::B),
                ("NC", tt_isa::arch::blackhole::dm::Mover::NC),
            ] {
                let words: Vec<String> = queue_words
                    .iter()
                    .map(|&(label, word)| format!("{label} {}", stall_word(self, mover.at(word))))
                    .collect();
                eprintln!(
                    "SKAM_STALL tile ({}, {}) mover {name} [{}]",
                    tile.x(),
                    tile.y(),
                    words.join(" ")
                );
            }
            // The dataflow words (`tt_isa::arch::blackhole::dataflow`), which
            // are what separates a role that never started from one waiting on
            // a peer: `ROLE_PROGRESS` holds the last batch a role retired
            // (`firmware/src/dataflow.rs::record_batch`), and `WAIT_REASON` is
            // written before every wait and cleared when it ends — `1 + action
            // + band` for a buffer wait (`:97`), `24 + which` for a release
            // (`:145`), `32` for a batch join (`:164`). The mover's own reason
            // is slot 0, the three Tensors roles are slots 1..3.
            let roles: Vec<String> = (0..3)
                .map(|role: u64| {
                    format!(
                        "T{role} batch {} wait {}",
                        stall_word(
                            self,
                            tt_isa::arch::blackhole::dataflow::ROLE_PROGRESS + role * 4
                        ),
                        stall_word(
                            self,
                            tt_isa::arch::blackhole::dataflow::WAIT_REASON + (role + 1) * 4
                        ),
                    )
                })
                .collect();
            eprintln!(
                "SKAM_STALL tile ({}, {}) dataflow [last batch, wait reason]: mover wait {} {}",
                tile.x(),
                tile.y(),
                stall_word(self, tt_isa::arch::blackhole::dataflow::WAIT_REASON),
                roles.join(" "),
            );
            eprintln!(
                "SKAM_STALL tile ({}, {}) barrier [counter {} poll {} ret {}]",
                tile.x(),
                tile.y(),
                stall_word(self, tt_isa::arch::blackhole::dm::BARRIER_COUNTER),
                stall_word(self, tt_isa::arch::blackhole::dm::BARRIER_POLL),
                stall_word(self, tt_isa::arch::blackhole::dm::BARRIER_RET),
            );
            use tt_isa::arch::blackhole::noc::niu;
            // The two counters a send can stop on: writes not yet out of the
            // NIU (the source-reuse fence) and the per-ID outstanding level.
            // Transaction id 0 is the multicast's (untagged), 1 the copies'.
            let untagged = niu::TxnId::new(0).expect("transaction id 0 exists");
            let copy = niu::TxnId::new(1).expect("transaction id 1 exists");
            eprintln!(
                "SKAM_STALL tile ({}, {}) niu Noc0 [wr_ack {} rd_resp {} out0 {} req0 {} req1 {}] \
                 Noc1 [wr_ack {} rd_resp {} out0 {} req0 {} req1 {}]",
                tile.x(),
                tile.y(),
                stall_word(self, niu::NOC0_BASE + niu::WR_ACK_RECEIVED),
                stall_word(self, niu::NOC0_BASE + niu::RD_RESP_RECEIVED),
                stall_word(self, niu::NOC0_BASE + niu::write_reqs_outgoing(untagged)),
                stall_word(self, niu::NOC0_BASE + niu::reqs_outstanding(untagged)),
                stall_word(self, niu::NOC0_BASE + niu::reqs_outstanding(copy)),
                stall_word(self, niu::NOC1_BASE + niu::WR_ACK_RECEIVED),
                stall_word(self, niu::NOC1_BASE + niu::RD_RESP_RECEIVED),
                stall_word(self, niu::NOC1_BASE + niu::write_reqs_outgoing(untagged)),
                stall_word(self, niu::NOC1_BASE + niu::reqs_outstanding(untagged)),
                stall_word(self, niu::NOC1_BASE + niu::reqs_outstanding(copy)),
            );
            if tile == waited_at && self.iface_at != 0 {
                let iface = u64::from(self.iface_at);
                let mut live = Vec::new();
                for cb in 0..crate::riscv::cb::COUNT {
                    let at = iface + u64::from(cb * crate::riscv::cb::STRIDE);
                    let Ok(counters) = self.read32(at + 24) else {
                        continue;
                    };
                    let Ok(pages) = self.read32(at + 12) else {
                        continue;
                    };
                    if pages == 0 && counters == 0 {
                        continue;
                    }
                    live.push(format!(
                        "cb{cb} pages {pages} acked {} received {}",
                        counters & 0xFFFF,
                        counters >> 16
                    ));
                }
                if live.is_empty() {
                    eprintln!(
                        "SKAM_STALL tile ({}, {}) cb interface {iface:#x}: every counter is zero",
                        tile.x(),
                        tile.y()
                    );
                } else {
                    eprintln!(
                        "SKAM_STALL tile ({}, {}) cb interface {iface:#x}: {}",
                        tile.x(),
                        tile.y(),
                        live.join("; ")
                    );
                }
            }
            if self.site_at != 0 {
                for site in 0..self.site_count {
                    let base = u64::from(self.site_at) + u64::from(site) * 96;
                    let mut words = [0u32; 96 / 4];
                    for (i, word) in words.iter_mut().enumerate() {
                        if let Ok(value) = self.read32(base + (i as u64) * 4) {
                            *word = value;
                        }
                    }
                    eprintln!(
                        "SKAM_STALL tile ({}, {}) site {site} {base:#x}: arrive {} credit {} ret {} \
                         one {} packed {} got {} done {} trip {} rx {} lead ({}, {}) remote {} \
                         words [{}]",
                        tile.x(),
                        tile.y(),
                        words[0],
                        words[1],
                        words[2],
                        words[4],
                        words[5],
                        words[6],
                        words[7],
                        words[23],
                        words[17],
                        words[14],
                        words[15],
                        words[18],
                        words
                            .iter()
                            .map(|word| format!("{word:#x}"))
                            .collect::<Vec<_>>()
                            .join(" "),
                    );
                }
            }
            if let Some(ring) = self.ring() {
                if ring.dispatcher == tile {
                    eprintln!(
                        "SKAM_STALL tile ({}, {}) ring [base {:#x} depth {} stride {} args_words {} head {}]",
                        tile.x(),
                        tile.y(),
                        ring.base,
                        ring.depth,
                        ring.stride,
                        ring.args_words,
                        self.ring_head(),
                    );
                }
            }
        }
        self.select(waited_at);
    }

    /// On a panic, print what the dispatcher decided with: the record words its
    /// descriptor carries and the first words of the DRAM record they name, so
    /// a card-only failure says whether the record is where the descriptor says
    /// and what the record holds. A diagnostic only: every read that fails is
    /// reported and ends the dump.
    fn report_panic(&mut self, mb: mailbox::launch::Mailbox) {
        self.report_mailboxes("the panicking tile's mailboxes");
        // Words 11..23 of B's descriptor, by their `DESC_*` number
        // (`src/runtime.rs`; the firmware has the same in
        // `firmware/src/dispatch.rs`). The slice starts at 11, so word `k` is
        // `words[k - 11]`: words 15 and 16 are the fan-out's return word and the
        // ring slot, not record fields.
        let mut words = [0u32; 13];
        for (k, word) in (11u32..24).zip(words.iter_mut()) {
            match self
                .read32(mb.dump_offset(k / mailbox::DUMP_ROW_WORDS, k % mailbox::DUMP_ROW_WORDS))
            {
                Ok(value) => *word = value,
                Err(status) => {
                    eprintln!(
                        "libskamandros: the dispatcher's descriptor could not be read: {status}"
                    );
                    return;
                }
            }
        }
        let w = |k: u32| words[(k - 11) as usize];
        eprintln!(
            "libskamandros: tile ({}, {}) B descriptor: ring base {:#x} depth {} stride {} writer offset {:#x}",
            self.tile.x(),
            self.tile.y(),
            w(11),
            w(12),
            w(13),
            w(14),
        );
        eprintln!(
            "libskamandros: tile ({}, {}) B descriptor: ret {:#x} ring slot {} module id {} record hi {:#010x} lo {:#010x} resident {} resident hi {:#010x} lo {:#010x} program base {:#x}",
            self.tile.x(),
            self.tile.y(),
            w(15),
            w(16),
            w(17),
            w(18),
            w(19),
            w(20),
            w(22),
            w(23),
            w(21),
        );
        // The block's tail: the completion counter (248) and, when a DMEM read
        // was refused, its four numbers (`firmware/src/dispatch.rs`, `READ_AT`
        // .. `READ_DONE`). `check_copy` refuses on congruence, length or an
        // address past MMIO, so these are the whole diagnosis.
        let mut tail = [0u32; 5];
        for (k, word) in (248u32..253).zip(tail.iter_mut()) {
            match self
                .read32(mb.dump_offset(k / mailbox::DUMP_ROW_WORDS, k % mailbox::DUMP_ROW_WORDS))
            {
                Ok(value) => *word = value,
                Err(_) => break,
            }
        }
        eprintln!(
            "libskamandros: tile ({}, {}) B block 248..252: done {} refused read at {:#x} to {:#x} len {} offset {}",
            self.tile.x(),
            self.tile.y(),
            tail[0],
            tail[1],
            tail[2],
            tail[3],
            tail[4],
        );
        // The header `load_module` reads: from the tile's L1 at the program
        // base, where the load puts it, and from DRAM at the record the
        // descriptor names. Either the record did not arrive, or it did and one
        // of the load's own checks refused it; the two reads tell those apart.
        let program_base = w(21);
        let mut l1 = [0u32; 8];
        for (k, word) in l1.iter_mut().enumerate() {
            match self.read32(u64::from(program_base) + 4 * k as u64) {
                Ok(value) => *word = value,
                Err(status) => {
                    eprintln!(
                        "libskamandros: the tile's header at program base {program_base:#x} could not be read: {status}"
                    );
                    return;
                }
            }
        }
        eprintln!(
            "libskamandros: tile ({}, {}) L1 at program base {:#x}, first eight words: {l1:#010x?} (magic {:#010x}, version {})",
            self.tile.x(),
            self.tile.y(),
            program_base,
            crate::program_cache::MAGIC,
            crate::program_cache::VERSION,
        );
        let (hi, lo) = (w(18), w(19));
        if hi == 0 {
            eprintln!("libskamandros: the dispatcher's descriptor names no DRAM record");
            return;
        }
        let (x, y) = ((hi & 0x3F) as u8, ((hi >> 6) & 0x3F) as u8);
        let channel_bytes = match self.dram_channel_bytes() {
            Ok(bytes) => bytes,
            Err(status) => {
                eprintln!("libskamandros: the record's channel size could not be read: {status}");
                return;
            }
        };
        for channel in self.dram_channels() {
            let at = match self.dram_endpoint(channel) {
                Ok(at) => at,
                Err(status) => {
                    eprintln!(
                        "libskamandros: channel {channel}'s endpoint could not be read: {status}"
                    );
                    return;
                }
            };
            if at.x() != x || at.y() != y {
                continue;
            }
            let address = u64::from(channel) * channel_bytes + u64::from(lo);
            // The header (`program_cache::HEADER_WORDS`, the firmware's `H_*`):
            // sixty words carry the record, the six program offsets/lengths/L1
            // offsets and the interface table's address and length.
            let mut raw = [0u8; 4 * 60];
            match self.dram_read(address, &mut raw) {
                Ok(()) => {
                    let header: Vec<u32> = raw
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().expect("four bytes")))
                        .collect();
                    eprintln!(
                        "libskamandros: record {address:#x} (channel {channel}): magic {:#010x} version {} id {} enables {:#x} flags {:#x} bytes {} args words {} ring writer {} iface {:#x} ({} words) setup {:#x} ({} words); expected magic {:#010x} and version {}",
                        header[0],
                        header[1],
                        header[2],
                        header[3],
                        header[4],
                        header[19],
                        header[10],
                        header[9],
                        header[11],
                        header[12],
                        header[13],
                        header[14],
                        crate::program_cache::MAGIC,
                        crate::program_cache::VERSION,
                    );
                    for i in 0..6u32 {
                        let offset = header[(20 + i) as usize];
                        let count = header[(26 + i) as usize];
                        let l1_at = header[(32 + i) as usize];
                        let destination = program_base.wrapping_add(l1_at);
                        let bytes = 4 * u64::from(count);
                        eprintln!(
                            "libskamandros:   program {i}: {count} words at +{l1_at:#x} (record +{offset:#x}) -> {destination:#x}..{:#x}, fits {}",
                            u64::from(destination) + bytes,
                            tt_isa::arch::blackhole::l1::program_fits(
                                u64::from(destination),
                                bytes
                            ),
                        );
                    }
                    let iface = header[11];
                    let iface_bytes = 4 * u64::from(header[12]);
                    eprintln!(
                        "libskamandros:   interface: {iface:#x}..{:#x}, fits {}",
                        u64::from(iface) + iface_bytes,
                        tt_isa::arch::blackhole::l1::program_fits(u64::from(iface), iface_bytes),
                    );
                }
                Err(status) => eprintln!(
                    "libskamandros: the record at {address:#x} (channel {channel}) could not be read back: {status}"
                ),
            }
            return;
        }
        eprintln!(
            "libskamandros: no DRAM channel answers at endpoint ({x}, {y}), which the record names"
        );
    }

    /// The five launch mailboxes' status and panic code, for a panic report.
    fn report_mailboxes(&mut self, why: &str) {
        for (name, other) in [
            ("B", mailbox::launch::Mailbox::b()),
            ("NC", mailbox::launch::Mailbox::nc()),
            ("T0", mailbox::launch::Mailbox::of(0)),
            ("T1", mailbox::launch::Mailbox::of(1)),
            ("T2", mailbox::launch::Mailbox::of(2)),
        ] {
            let status = self.read32(other.status());
            let code = self.read32(other.panic_code());
            match (status, code) {
                (Ok(status), Ok(code)) => eprintln!(
                    "libskamandros: {why}: {name} status {status:#010x} panic code {code}"
                ),
                (status, code) => {
                    eprintln!("libskamandros: {why}: {name} status {status:?} panic code {code:?}")
                }
            }
        }
        // B's launch message: whether the launch it panicked in had a program,
        // an argument base and an enable word at all. A panic inside
        // `load_module` leaves the load's own message, not the role programs.
        let b = mailbox::launch::Mailbox::b();
        let message = (
            self.read32(b.program_addr()),
            self.read32(b.program_len()),
            self.read32(b.args()),
            self.read32(b.enables()),
            self.read32(b.generation()),
            self.read32(b.ack()),
        );
        match message {
            (Ok(program), Ok(words), Ok(args), Ok(enables), Ok(generation), Ok(ack)) => eprintln!(
                "libskamandros: {why}: B launch message program {program:#x} words {words} args {args:#x} enables {enables:#x} generation {generation} ack {ack}"
            ),
            _ => eprintln!("libskamandros: {why}: B's launch message could not be read"),
        }
    }

    /// Place a RISC-V program and its launch arguments, run it on RISCV B to
    /// completion, and report a refusal.
    #[allow(dead_code)]
    pub fn run_program(
        &mut self,
        program_at: u32,
        args_at: u32,
        words: &[u32],
        args: &[u32],
    ) -> Result<u32, ttStatus> {
        self.refuse_if_wedged()?;
        if words.is_empty() {
            let status = ttStatus::TT_ERROR_EMPTY_PROGRAM;
            eprintln!(
                "libskamandros: {status}: no program words were given to run at {program_at:#x}"
            );
            return Err(status);
        }
        if (program_at as u64) + 4 * words.len() as u64 > args_at as u64 {
            let status = ttStatus::TT_ERROR_PROGRAM_OVERLAPS_ARGS;
            eprintln!(
                "libskamandros: {status}: a program of {} words at {program_at:#x} ends at {:#x}, past the arguments base {args_at:#x}",
                words.len(),
                (program_at as u64) + 4 * words.len() as u64
            );
            return Err(status);
        }
        self.place(program_at, words)?;
        let args_bytes: Vec<u8> = args.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.l1_write(u64::from(args_at), &args_bytes)?;
        let mb = mailbox::launch::Mailbox::b();
        let generation = self.launch(
            mb,
            program_at,
            words.len() as u32,
            args_at,
            mailbox::launch::ENABLE_B,
        )?;
        self.await_launch(mb, generation)?;
        self.read32(mb.result())
    }
}

/// The Quasar launch layer.
///
/// A Quasar launch has no dispatch firmware between the host and the harts: the
/// host stages the launch words, points each enabled hart at its image and
/// releases it. The protocol is skamandros's own, carried in the word layout
/// `tt_isa::arch::quasar::mailbox` names; the architecture's part is the reset
/// registers and the boot vectors, both from [`Quasar`].
///
/// tt-isa records that a Quasar *mover* boots at L1 word 0, which holds a jump
/// to `MEM_DM_FIRMWARE_BASE` (`qa_hal_tensix.cpp:109-112`), and that a TRISC has
/// a reset-PC register and override in its engine window. The qsr simulator was
/// measured to run both: a DM image at `0xF000` after a jump at 0, and a TRISC
/// image at `0x12000` with its reset PC and override set. Its movers hold reset
/// with the bit *clear* and count a set bit as running (`tt_sim_risc_reset.cpp`,
/// `inverted_reset_polarity`), while a TRISC uses the set-is-held polarity of
/// the rest of the tile.
///
/// Nothing lowers a kernel to this protocol yet, so the layer is exercised by
/// the device test that drives a hand-encoded mover on the qsr simulator.
#[allow(dead_code)]
impl Device {
    /// Read one 64-bit tile word (a Quasar mover's reset register is read and
    /// written as 64 bits; `tt_sim_risc_reset.cpp`).
    pub fn read64(&mut self, address: u64) -> Result<u64, ttStatus> {
        let mut bytes = [0u8; 8];
        let tile = self.tile;
        self.window_read(tile, address, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }
    /// Write one 64-bit tile word. See [`Device::read64`].
    pub fn write64(&mut self, address: u64, value: u64) -> Result<(), ttStatus> {
        let tile = self.tile;
        self.window_write(tile, address, &value.to_le_bytes())
    }

    /// Hold (`held`) or release one Quasar hart.
    ///
    /// The register and bit come from [`Quasar::reset`], which refuses a
    /// Blackhole core: a Quasar has eight movers (bits 8..=15 of the tile's
    /// reset register) and four TRISCs per engine (bits 11..=14 of that
    /// engine's `SOFT_RESET_0`).
    pub fn quasar_set_reset(&mut self, core: Core, held: bool) -> Result<(), ttStatus> {
        if self.arch != Architecture::Quasar {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: Quasar's hart reset registers are being driven, and this device is {}",
                self.arch.name()
            );
            return Err(status);
        }
        let (register, bit) = Quasar::reset(core).map_err(|e| {
            let status = ttStatus::TT_ERROR_RESET_PC;
            eprintln!("libskamandros: {status}: Quasar has no reset bit for {core:?}: {e}");
            status
        })?;
        match core {
            Core::Dm(_) => {
                // A mover holds reset with the bit clear and runs with it set.
                let value = self.read64(register)?;
                let value = if held {
                    value & !(1u64 << bit)
                } else {
                    value | (1u64 << bit)
                };
                self.write64(register, value)
            }
            Core::Math { .. } => {
                let value = self.read32(register)?;
                let value = if held {
                    value | (1 << bit)
                } else {
                    value & !(1 << bit)
                };
                self.write32(register, value)
            }
            Core::B | Core::T0 | Core::T1 | Core::T2 | Core::NC => {
                let status = ttStatus::TT_ERROR_RESET_PC;
                eprintln!(
                    "libskamandros: {status}: Quasar's reset path covers its movers and TRISCs, and {core:?} is neither"
                );
                Err(status)
            }
        }
    }

    /// Point `core` at `at`, so releasing it starts that image.
    ///
    /// A mover has no reset-PC register: it fetches at L1 word 0, so the jump
    /// to `at` is written there (`MEM_DM_FIRMWARE_BASE` is the image base,
    /// `qa_hal_tensix.cpp:109-112`). A TRISC gets its own reset PC and the
    /// override that makes the core use it (`tt_isa::arch::quasar`'s engine
    /// registers).
    pub fn quasar_start_at(&mut self, core: Core, at: u64) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        if self.arch != Architecture::Quasar {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: Quasar's boot vectors are being written, and this device is {}",
                self.arch.name()
            );
            return Err(status);
        }
        match core {
            Core::Dm(_) => {
                let at = i32::try_from(at).map_err(|_| {
                    let status = ttStatus::TT_ERROR_RESET_PC;
                    eprintln!(
                        "libskamandros: {status}: a mover boots through a `jal` at L1 word 0, and \
                         {at:#x} does not fit its signed offset"
                    );
                    status
                })?;
                let jump = crate::riscv::jal(0, at);
                self.l1_write(0, &jump.to_le_bytes())
            }
            Core::Math { .. } => {
                let at = u32::try_from(at).map_err(|_| {
                    let status = ttStatus::TT_ERROR_RESET_PC;
                    eprintln!(
                        "libskamandros: {status}: a TRISC's reset-PC register is one word, and \
                         {at:#x} does not fit it"
                    );
                    status
                })?;
                let pc = Quasar::reset_pc_register(core)
                    .map_err(|e| {
                        let status = ttStatus::TT_ERROR_RESET_PC;
                        eprintln!(
                            "libskamandros: {status}: Quasar has no reset-PC register for \
                             {core:?}: {e}"
                        );
                        status
                    })?
                    .ok_or_else(|| {
                        let status = ttStatus::TT_ERROR_RESET_PC;
                        eprintln!(
                            "libskamandros: {status}: {core:?} has no reset-PC register, so it \
                             cannot be pointed at {at:#x}"
                        );
                        status
                    })?;
                self.write32(pc, at)?;
                let (register, bit) = Quasar::reset_pc_override(core)
                    .map_err(|e| {
                        let status = ttStatus::TT_ERROR_RESET_PC;
                        eprintln!(
                            "libskamandros: {status}: Quasar has no reset-PC override for \
                             {core:?}: {e}"
                        );
                        status
                    })?
                    .ok_or_else(|| {
                        let status = ttStatus::TT_ERROR_RESET_PC;
                        eprintln!(
                            "libskamandros: {status}: {core:?} has no reset-PC override, so its \
                             reset PC at {pc:#x} would not be used"
                        );
                        status
                    })?;
                let current = self.read32(register)?;
                self.write32(register, current | bit)
            }
            Core::B | Core::T0 | Core::T1 | Core::T2 | Core::NC => {
                let status = ttStatus::TT_ERROR_RESET_PC;
                eprintln!(
                    "libskamandros: {status}: Quasar's boot vectors belong to its movers and TRISCs, and {core:?} is neither"
                );
                Err(status)
            }
        }
    }

    /// Stage a Quasar launch's program address, length and arguments base.
    pub fn quasar_prepare(&mut self, text: u32, words: u32, args: u32) -> Result<(), ttStatus> {
        self.refuse_if_wedged()?;
        if self.arch != Architecture::Quasar {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: a Quasar launch is being staged on a {} device",
                self.arch.name()
            );
            return Err(status);
        }
        self.stage_words(quasar_mailbox::PROGRAM_ADDR, &[text])?;
        self.stage_words(quasar_mailbox::PROGRAM_LEN, &[words])?;
        self.stage_words(quasar_mailbox::ARGS, &[args])?;
        Ok(())
    }

    /// Start the staged Quasar launch with a fresh generation, and return it.
    pub fn quasar_start(&mut self) -> Result<u32, ttStatus> {
        self.refuse_if_wedged()?;
        if self.arch != Architecture::Quasar {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: a Quasar launch generation is being written on a {} device",
                self.arch.name()
            );
            return Err(status);
        }
        self.launch_seq = self.launch_seq.wrapping_add(1).max(1);
        let generation = self.launch_seq;
        self.write32(quasar_mailbox::GENERATION, generation)?;
        Ok(generation)
    }

    /// Stage one Quasar launch and start it: program address, length, arguments
    /// base, the enabled-hart mask, then a fresh generation.
    pub fn quasar_launch(
        &mut self,
        text: u32,
        words: u32,
        args: u32,
        enables: u32,
    ) -> Result<u32, ttStatus> {
        self.quasar_prepare(text, words, args)?;
        self.stage_words(quasar_mailbox::ENABLES, &[enables])?;
        self.quasar_start()
    }

    /// Wait for a Quasar hart to acknowledge `generation`.
    ///
    /// The hart writes the generation it finished into `ACK`; a panic is the
    /// same status word the Blackhole firmware publishes. The budget is
    /// simulated cycles on the simulator and wall clock on silicon, as
    /// [`Device::await_launch`] describes.
    pub fn quasar_await(&mut self, generation: u32) -> Result<(), ttStatus> {
        let mut waited = 0u64;
        let started = std::time::Instant::now();
        let limit = std::time::Duration::from_nanos(budget()).max(SILICON_MIN_WAIT);
        loop {
            if self.read32(quasar_mailbox::ACK)? == generation {
                return Ok(());
            }
            if self.read32(quasar_mailbox::STATUS)? == status::PANICKED {
                let refused = ttStatus::TT_ERROR_PROGRAM_REFUSED;
                eprintln!(
                    "libskamandros: {refused}: tile ({}, {}) wrote PANICKED with code {} while the launch waited for generation {generation}",
                    self.tile.x(),
                    self.tile.y(),
                    self.read32(quasar_mailbox::PANIC_CODE)?
                );
                return Err(refused);
            }
            let expired = if self.link.is_simulated() {
                waited >= budget()
            } else {
                let elapsed = started.elapsed();
                if elapsed > POLL_BUSY_WINDOW {
                    std::thread::sleep(POLL_INTERVAL);
                }
                elapsed >= limit
            };
            if expired {
                let status = ttStatus::TT_ERROR_FIRMWARE_TIMEOUT;
                self.wedged = true;
                let held = self.read32(quasar_mailbox::ACK)?;
                eprintln!(
                    "libskamandros: {status}: tile ({}, {}) did not acknowledge generation {generation} at {:#x} within {limit:?}: the word is static at {held:#010x}",
                    self.tile.x(),
                    self.tile.y(),
                    quasar_mailbox::ACK
                );
                self.note_stall(
                    "quasar_await (ack)".into(),
                    Some(quasar_mailbox::ACK),
                    Some(held),
                    generation,
                    vec![("bound".into(), format!("{limit:?}"))],
                    &[],
                );
                return Err(status);
            }
            self.clock(CYCLES_PER_POLL);
            waited += u64::from(CYCLES_PER_POLL);
        }
    }

    /// Hold every Quasar hart on every tile and clear the launch words.
    ///
    /// The counterpart of [`Device::quiesce`] for this architecture: no
    /// dispatch firmware runs, so stopping a launch is the host's own sequence.
    pub fn quasar_quiesce(&mut self) -> Result<(), ttStatus> {
        if self.arch != Architecture::Quasar {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: Quasar's harts and launch words are being held, and this device is {}",
                self.arch.name()
            );
            return Err(status);
        }
        let tiles = self.tiles.clone();
        let mut first: Result<(), ttStatus> = Ok(());
        for tile in tiles {
            self.select(tile);
            for hart in 0..8 {
                if let Err(e) = self.quasar_set_reset(Core::Dm(hart), true) {
                    first = first.and(Err(e));
                }
            }
            for engine in 0..4 {
                for trisc in 0..4 {
                    let core = Core::Math { engine, trisc };
                    if let Err(e) = self.quasar_set_reset(core, true) {
                        first = first.and(Err(e));
                    }
                }
            }
            for word in [
                quasar_mailbox::GENERATION,
                quasar_mailbox::ACK,
                quasar_mailbox::PROGRAM_ADDR,
                quasar_mailbox::PROGRAM_LEN,
                quasar_mailbox::ARGS,
                quasar_mailbox::ENABLES,
                quasar_mailbox::STATUS,
                quasar_mailbox::PANIC_CODE,
            ] {
                if let Err(e) = self.write32(word, 0) {
                    first = first.and(Err(e));
                }
            }
        }
        // Every staged program and argument block is gone with the harts.
        self.exec_started.clear();
        self.placed.clear();
        self.staged.clear();
        self.backend_released.clear();
        self.configured.clear();
        self.installed = None;
        self.module_plan = None;
        first
    }
}

impl Device {
    /// Point the window at `address` in `tile`, unless it already is.
    fn retarget(
        &mut self,
        tile: NocCoord,
        address: u64,
        write: bool,
        ordering: u64,
    ) -> Result<(), ttStatus> {
        let window = self.link.window();
        self.retarget_in(window, tile, address, write, ordering)
    }

    /// [`Device::retarget`] for a named window: the DMA engine writes through
    /// its own, and the host must not share the one it reconfigures per
    /// transfer.
    fn retarget_in(
        &mut self,
        window: u16,
        tile: NocCoord,
        address: u64,
        write: bool,
        ordering: u64,
    ) -> Result<(), ttStatus> {
        // The window configuration below is Blackhole's: the array's stride,
        // its bit layout and the aperture's size. Quasar's is not transcribed
        // yet, so a host access is refused instead of being aimed at an
        // address the model may not decode.
        if self.arch != Architecture::Blackhole {
            let status = ttStatus::TT_ERROR_UNSUPPORTED;
            eprintln!(
                "libskamandros: {status}: window {window}'s TLB configuration is Blackhole's, and this device is {} (address {address:#x})",
                self.arch.name()
            );
            return Err(status);
        }
        let words = tlb_words(address, tile, write, ordering)?;
        // `libttsim` does not model the static virtual channel: its Blackhole
        // `tlb_translate` refuses any `tlb_cfg2` outside `0xE7`
        // (`~/Dev/cpp/ttsim/src/libttsim.cpp:316`), which is exactly the four
        // fields UMD's *simulator* TLB handle clears before writing the register
        // (`TTSimTlbHandle::configure`, `tt_sim_tlb_handle.cpp:66-75`: "These
        // fields are not supported for TTSim, so we set them to 0"). The silicon
        // configuration stays as `tlb_words` encodes it: the static channel is
        // what keeps a transfer from waiting on per-transaction arbitration.
        let words = if self.link.is_simulated() {
            let mut sim = words;
            sim[2] &= !SIM_TLB_CFG2_UNMODELLED;
            sim
        } else {
            words
        };
        // The poll window is compared against its own record, so writing
        // through one window never invalidates the other's.
        let poll = window == self.link.poll_window();
        let current = if poll { self.poll_shadow } else { self.shadow };
        if current == Some((window, words)) {
            return Ok(());
        }
        // The configuration array is 12 bytes per window on Blackhole
        // (`blackhole.c:153-154`, `TLB_REG_SIZE`; UMD `pci_device.cpp:884-890`
        // with `TLB_CFG_REG_SIZE_BYTES`), so *this* session's window is
        // configured at `12 * window`. Writing window 0's register while
        // addressing window `n` would retarget another process's window and
        // leave ours unconfigured.
        let base = TLB_CONFIG_BASE + 12 * u64::from(window);
        for (i, word) in words.iter().enumerate() {
            self.bar_write32(base + 4 * i as u64, *word)?;
        }
        let programmed = Some((window, words));
        if poll {
            self.poll_shadow = programmed;
        } else {
            self.shadow = programmed;
        }
        Ok(())
    }

    fn window_write(&mut self, tile: NocCoord, address: u64, bytes: &[u8]) -> Result<(), ttStatus> {
        self.window_write_ordered(tile, address, bytes, RELAXED_AXI)
    }

    /// [`Device::window_write`] with the AXI ordering the card must apply to
    /// the stores.
    fn window_write_ordered(
        &mut self,
        tile: NocCoord,
        address: u64,
        bytes: &[u8],
        ordering: u64,
    ) -> Result<(), ttStatus> {
        // Quasar has no host TLB window in this driver (see `Link::tile_write`):
        // the tile coordinate and the address inside it are the whole access.
        if self.arch != Architecture::Blackhole {
            return self.link.tile_write(tile, address, bytes);
        }
        let mut done = 0usize;
        while done < bytes.len() {
            let at = address + done as u64;
            let base = at & !(WINDOW_SIZE - 1);
            let offset = at - base;
            let here = (bytes.len() - done).min((WINDOW_SIZE - offset) as usize);
            self.retarget(tile, base, true, ordering)?;
            let bar = self.window_bar_offset() + offset;
            check_bar0(bar, here)?;
            self.link
                .bulk_write(BAR0_BASE + bar, &bytes[done..done + here]);
            done += here;
        }
        Ok(())
    }

    fn window_read(
        &mut self,
        tile: NocCoord,
        address: u64,
        out: &mut [u8],
    ) -> Result<(), ttStatus> {
        let window = self.link.window();
        self.window_read_in(window, tile, address, out)
    }

    /// [`Device::window_read`] through a named window: the launch path polls
    /// the completion through its own read-configured window, so the one the
    /// record is written through keeps the write configuration.
    fn window_read_in(
        &mut self,
        window: u16,
        tile: NocCoord,
        address: u64,
        out: &mut [u8],
    ) -> Result<(), ttStatus> {
        if self.arch != Architecture::Blackhole {
            return self.link.tile_read(tile, address, out);
        }
        let mut done = 0usize;
        while done < out.len() {
            let at = address + done as u64;
            let base = at & !(WINDOW_SIZE - 1);
            let offset = at - base;
            let here = (out.len() - done).min((WINDOW_SIZE - offset) as usize);
            self.retarget_in(window, tile, base, false, STRICT_AXI)?;
            let bar = u64::from(window) * WINDOW_SIZE + offset;
            check_bar0(bar, here)?;
            self.link
                .bulk_read(BAR0_BASE + bar, &mut out[done..done + here]);
            done += here;
        }
        Ok(())
    }

    fn bar_write32(&self, offset: u64, value: u32) -> Result<(), ttStatus> {
        check_bar0(offset, 4)?;
        self.link
            .mem_write(BAR0_BASE + offset, &value.to_le_bytes());
        Ok(())
    }

    fn bar_read32(&self, offset: u64) -> Result<u32, ttStatus> {
        check_bar0(offset, 4)?;
        let mut word = [0u8; 4];
        self.link.mem_read(BAR0_BASE + offset, &mut word);
        Ok(u32::from_le_bytes(word))
    }

    /// Point the window at `base` and confirm the card took it.
    ///
    /// A host store through the window is ordered by the CPU's own fence, but a
    /// DMA transfer is read by the *engine*, which is not behind this core's
    /// stores. UMD allocates its DMA window with `verify_config=true` for this
    /// reason (`pcie_protocol.cpp:548-560`): every configure reads the words
    /// back before the engine is started.
    fn retarget_verified(
        &mut self,
        tile: NocCoord,
        base: u64,
        write: bool,
        ordering: u64,
    ) -> Result<(), ttStatus> {
        let window = self.link.window();
        self.retarget_verified_in(window, tile, base, write, ordering)
    }

    /// [`Device::retarget_verified`] for a named window.
    fn retarget_verified_in(
        &mut self,
        window: u16,
        tile: NocCoord,
        base: u64,
        write: bool,
        ordering: u64,
    ) -> Result<(), ttStatus> {
        self.retarget_in(window, tile, base, write, ordering)?;
        let words = tlb_words(base, tile, write, ordering)?;
        let at = TLB_CONFIG_BASE + 12 * u64::from(window);
        let mut read: [Option<u32>; 3] = [None; 3];
        for attempt in 0..CONFIG_POLLS {
            let landed = (0..3).all(|i| {
                read[i as usize] = self.bar_read32(at + 4 * i).ok();
                read[i as usize] == Some(words[i as usize])
            });
            if landed {
                return Ok(());
            }
            if attempt + 1 == CONFIG_POLLS {
                break;
            }
        }
        let status = ttStatus::TT_ERROR_DEVICE;
        eprintln!(
            "libskamandros: {status}: window {window}'s configuration words at {at:#x} read {read:08x?} over {CONFIG_POLLS} reads, not {words:08x?} (tile ({}, {}), {write} window, base {base:#x})",
            tile.x(),
            tile.y()
        );
        Err(status)
    }

    /// The pinned DMA buffer, allocated on first use.
    fn ensure_dma(&mut self) -> Result<(), ttStatus> {
        if self.dma.is_some() {
            return Ok(());
        }
        let Link::Driver(kmd) = &self.link else {
            return Ok(());
        };
        self.dma = Some(kmd.allocate_dma(DMA_CHUNK)?);
        Ok(())
    }

    /// Copy `bytes` to `address` on `tile` through the PCIe DMA engine.
    ///
    /// Returns `Ok(false)` when there is no engine (the simulator), so the
    /// caller falls back to the window.
    fn dma_write(&mut self, tile: NocCoord, address: u64, bytes: &[u8]) -> Result<bool, ttStatus> {
        self.ensure_dma()?;
        let Some(mut dma) = self.dma.take() else {
            return Ok(false);
        };
        let result = self.dma_write_chunks(tile, address, bytes, &mut dma);
        self.dma = Some(dma);
        result.map(|()| true)
    }

    fn dma_write_chunks(
        &mut self,
        tile: NocCoord,
        address: u64,
        bytes: &[u8],
        dma: &mut crate::kmd::DmaBuffer,
    ) -> Result<(), ttStatus> {
        let window = self.link.dma_window();
        let mut done = 0usize;
        while done < bytes.len() {
            let at = address + done as u64;
            let base = at & !(WINDOW_SIZE - 1);
            let offset = at - base;
            let room = (WINDOW_SIZE - offset) as usize;
            let here = (bytes.len() - done).min(room).min(dma.size);
            self.retarget_verified_in(window, tile, base, true, RELAXED_AXI)?;
            // The engine reads the window at its AXI address, which is the
            // window's offset in BAR0 (`architecture_tlbs.cpp:22-40`: the 2 MiB
            // class's `bar_offset` is 0, so the address is `id * 2 MiB`).
            let window_axi = u64::from(window) * WINDOW_SIZE + offset;
            let axi = u32::try_from(window_axi).map_err(|_| {
                let status = ttStatus::TT_ERROR_ARGUMENT;
                eprintln!(
                    "libskamandros: {status}: window {window} at offset {offset:#x} has AXI \
                     address {window_axi:#x}, which does not fit the word the engine is given"
                );
                status
            })?;
            let outcome = match &self.link {
                Link::Driver(kmd) => kmd.dma_h2d(axi, &bytes[done..done + here], dma),
                Link::Sim(_) => {
                    let status = ttStatus::TT_ERROR_UNSUPPORTED;
                    eprintln!(
                        "libskamandros: {status}: the DMA engine is reached only through the tt-kmd link, and this device is the simulator ({here} bytes at {at:#x})"
                    );
                    return Err(status);
                }
            };
            if let Err(status) = outcome {
                if status == ttStatus::TT_ERROR_FIRMWARE_TIMEOUT {
                    self.wedged = true;
                }
                return Err(status);
            }
            done += here;
        }
        Ok(())
    }

    fn check_l1(&self, address: u64, len: usize) -> Result<(), ttStatus> {
        let end = address.checked_add(len as u64).ok_or_else(|| {
            let status = ttStatus::TT_ERROR_L1_ADDRESS_OVERFLOW;
            eprintln!("libskamandros: {status}: an L1 access of {len} bytes at {address:#x} overflows the address space");
            status
        })?;
        if end > self.arch.l1_size() {
            let status = ttStatus::TT_ERROR_L1_ACCESS;
            eprintln!(
                "libskamandros: {status}: an L1 access of {len} bytes at {address:#x} ends at {end:#x}, past the {:#x} bytes of {} L1",
                self.arch.l1_size(),
                self.arch.name()
            );
            return Err(status);
        }
        Ok(())
    }

    pub(crate) fn set_core_reset(&mut self, core: Core, held: bool) -> Result<(), ttStatus> {
        let current = self.read32(soft_reset_register())?;
        let updated = if held {
            current | soft_reset_mask(core)
        } else {
            current & !soft_reset_mask(core)
        };
        if updated != current {
            self.write32(soft_reset_register(), updated)?;
        }
        Ok(())
    }
}

/// The byte offset of this session's window within BAR0.
impl Device {
    fn window_bar_offset(&self) -> u64 {
        u64::from(self.link.window()) * WINDOW_SIZE
    }
}

/// One word for the stall dump: the value, or `?` when the read is refused, so
/// one undecodable address cannot end the dump before the useful words.
fn stall_word(device: &mut Device, at: u64) -> String {
    match device.read32(at) {
        Ok(value) => format!("{value:#010x}"),
        Err(_) => "?".into(),
    }
}

/// Word `k` of RISCV B's descriptor block, in its mailbox's dump area. The same
/// addressing `src/runtime.rs`'s `descriptor_at` uses.
fn descriptor_word(k: u32) -> u64 {
    mailbox::launch::Mailbox::b()
        .dump_offset(k / mailbox::DUMP_ROW_WORDS, k % mailbox::DUMP_ROW_WORDS)
}

/// Refuse an access BAR0 would not decode: past the window aperture, or into
/// the configuration array.
fn check_bar0(offset: u64, len: usize) -> Result<(), ttStatus> {
    if len == 0 {
        let status = ttStatus::TT_ERROR_BAR0_ZERO_LENGTH;
        eprintln!("libskamandros: {status}: a zero-length BAR0 access at offset {offset:#x}");
        return Err(status);
    }
    let end = offset.checked_add(len as u64).ok_or_else(|| {
        let status = ttStatus::TT_ERROR_BAR0_OVERFLOW;
        eprintln!("libskamandros: {status}: a BAR0 access of {len} bytes at offset {offset:#x} overflows the address space");
        status
    })?;
    let in_aperture = end <= 202 * WINDOW_SIZE;
    let in_config = offset >= TLB_CONFIG_BASE && end <= TLB_CONFIG_BASE + 210 * 12;
    // The ARC's APB window, the last MiB of BAR0: `ARC_APB_BAR0_XBAR_OFFSET_START`
    // (`blackhole_implementation.hpp:222`), where the message-queue doorbell is.
    let in_arc_apb = offset >= ARC_APB_BAR0 && end <= crate::kmd::BAR0_BYTES;
    if !in_aperture && !in_config && !in_arc_apb {
        let status = ttStatus::TT_ERROR_BAR0_NOT_DECODED;
        eprintln!(
            "libskamandros: {status}: a BAR0 access of {len} bytes at {offset:#x} (ending {end:#x}) is outside the window apertures, the TLB configuration array and the ARC's APB"
        );
        return Err(status);
    }
    Ok(())
}

/// The third TLB configuration dword's fields that `libttsim` does not model:
/// ordering, the static virtual channel, its buddy and its class (bits 6-7, 9,
/// 11 and 12-13 of the dword). UMD's simulator TLB handle clears the same four
/// before writing the register (`tt_sim_tlb_handle.cpp:66-75`), and `libttsim`
/// refuses a word with any of them set (`libttsim.cpp:316`).
const SIM_TLB_CFG2_UNMODELLED: u32 = (0b11 << 6) | (1 << 9) | (1 << 11) | (0b11 << 12);

/// Encode the three dwords of a 2 MiB unicast window on NoC #0.
///
/// This is UMD's `tlb_data` for Blackhole (`blackhole_implementation.hpp:24-43`,
/// `tlb.hpp`) plus the two settings a *transfer* window gets:
/// `TlbWindow::make_tlb_config` (`tlb_window.cpp:43-61`) fills the static
/// virtual channel from `ArchitectureTlbs::get_static_vc(flags)`
/// (`architecture_tlbs.cpp:42-57`: `static_vc = 1`, and the buddy is 1 for a
/// read window and 0 for a write), and `configure` defaults to
/// `IoOrdering::Strict`. A window without a static VC is arbitrated per
/// transaction, which is what made every host store wait for its own round
/// trip.
fn tlb_words(
    base_address: u64,
    tile: NocCoord,
    write: bool,
    ordering: u64,
) -> Result<[u32; 3], ttStatus> {
    if base_address % WINDOW_SIZE != 0 {
        let status = ttStatus::TT_ERROR_WINDOW_ALIGNMENT;
        eprintln!(
            "libskamandros: {status}: a window base of {base_address:#x} is not a multiple of the {WINDOW_SIZE:#x} byte window (tile ({}, {}))",
            tile.x(),
            tile.y()
        );
        return Err(status);
    }
    // Field positions, `HostToDeviceTLBs.md`: local offset 43 bits, then the
    // unicast end coordinate, NoC index, ordering and the static channel.
    const OFFSET_BITS: u32 = 43;
    const X_END: u32 = 43;
    const Y_END: u32 = 49;
    const NOC: u32 = 67;
    const ORDERING: u32 = 70;
    const STATIC_VC: u32 = 73;
    const STATIC_VC_BUDDY: u32 = 75;
    const STATIC_VC_CLASS: u32 = 76;

    let mut words = [0u32; 3];
    place(
        &mut words,
        0,
        OFFSET_BITS,
        base_address >> (64 - OFFSET_BITS),
    );
    place(&mut words, X_END, 6, u64::from(tile.x()));
    place(&mut words, Y_END, 6, u64::from(tile.y()));
    // NoC #0: the only NoC libttsim decodes.
    place(&mut words, NOC, 1, 0);
    place(&mut words, ORDERING, 2, ordering);
    place(&mut words, STATIC_VC, 1, 1);
    place(&mut words, STATIC_VC_BUDDY, 1, u64::from(!write));
    place(&mut words, STATIC_VC_CLASS, 2, 0);
    Ok(words)
}

/// Set `count` bits of `value` at `first_bit`, in a 96-bit little-endian field.
fn place(words: &mut [u32; 3], first_bit: u32, count: u32, value: u64) {
    debug_assert!(first_bit + count <= 96);
    debug_assert!(count == 64 || value < (1u64 << count));
    let mut bits = value;
    let mut bit = first_bit;
    let mut remaining = count;
    while remaining > 0 {
        let word = (bit / 32) as usize;
        let shift = bit % 32;
        let here = remaining.min(32 - shift);
        let mask = if here == 32 {
            u32::MAX
        } else {
            ((1u32 << here) - 1) << shift
        };
        words[word] = (words[word] & !mask) | (((bits as u32) << shift) & mask);
        bits >>= here;
        bit += here;
        remaining -= here;
    }
}

/// Re-exported so the runtime need not depend on the location of the program
/// arena; this is where every program lives in L1, named by its launch message.
pub const PROGRAM_AREA: u64 = l1::KERNEL_CONFIG.base;

/// The ring's first byte: [`PROGRAM_AREA`] rounded up to the 32 bytes a host
/// burst writes. `KERNEL_CONFIG.base` is 16-byte aligned, so without the round
/// every slot record would begin with a byte-wise head before its 32-byte
/// stores. The 16 bytes of padding under the ring are unused.
pub const fn ring_base() -> u64 {
    (PROGRAM_AREA + 31) & !31
}

/// Bytes reserved for one mover's argument array: the widest array the model
/// builds. The 24-head `stitch` takes 25 tensor parameters, and a parameter is
/// its base and page (`INTERLEAVED_WORDS = 2`) after the 17-word head (the
/// eight grid/interface words, the channel count and the eight channel
/// endpoints), so 67 words = 268 bytes. A ring slot is sized from the module's
/// own array width, so this is only the width bound a launch checks against.
pub const ARGS_BLOCK: u32 = 0x1000;

/// Most words one argument array may hold on the dispatcher path: the fan-out
/// patches a copy through the scratch region at the end of B's dump block
/// (`firmware/src/dispatch.rs`, `SCRATCH_AT`..`DONE_AT`). The dump block is
/// sixteen rows of sixteen words (`mailbox::DUMP_MAX_ROWS` /
/// `DUMP_ROW_WORDS`), words 0..23 are the descriptor, and the scratch starts
/// at 24 and ends where the completion word must sit, so 224 words (896 B) is
/// the block's own capacity: it carries up to 12 tensor parameters
/// (`ARG_HEAD` 8 + 12 x `INTERLEAVED_WORDS` 18 = 224), which covers the
/// model's widest launch, `delta` at 7 parameters (134 words, 536 B). A wider
/// module (the 25-parameter `stitch`, 458 words) still does not fit; carrying
/// it needs the scratch outside the mailbox block.
pub const RING_MAX_ARGS_WORDS: u32 = 224;

/// Slots in the device-wide command ring. It is one region at
/// [`PROGRAM_AREA`] shared by every module. The ring's depth is the queue's
/// capacity: a launch that would lap a slot whose generation has not been
/// acknowledged is refused, so the depth must hold every outstanding launch's
/// argument array. Twenty-four is the deepest queue this driver exposes.
pub const RING_DEPTH: u32 = 24;

/// Smallest dense program staging reserve: a module whose packed programs are
/// smaller than this still gets this much, so the staging area has a floor.
pub const STAGE_MIN: u32 = 1024;

/// Words the CB interface table may hold: every Blackhole CB of eight words
/// (`crate::riscv::cb`, tt-metal's `NUM_CIRCULAR_BUFFERS`).
pub const IFACE_WORDS_MAX: u32 = crate::riscv::cb::COUNT * crate::riscv::cb::STRIDE / 4;

/// Bytes one argument array occupies in a ring slot: its words, rounded up to
/// the 16 bytes a NoC write needs.
pub const fn array_bytes(args_words: u32) -> u32 {
    (args_words * 4).next_multiple_of(16)
}

/// The writer's array, as a byte offset from a slot's reader array.
pub const fn slot_writer_offset(args_words: u32) -> u32 {
    array_bytes(args_words)
}

/// Bytes one slot occupies: the reader array, the writer array and the
/// record's tag and generation (twelve bytes at `2 * array_bytes`), rounded to
/// the 32 bytes the host writes, then a whole 32-byte block for the done word
/// at `stride - 4`. The done word must not fall inside the record's rounding:
/// at the widest argument array the record's last 32-byte store would otherwise
/// overwrite it with padding.
pub const fn slot_bytes(args_words: u32) -> u32 {
    (2 * array_bytes(args_words) + 12).next_multiple_of(32) + 32
}

/// Bytes reserved above the argument arrays for the fan-out lists; they grow up
/// from `program_end - GROUPS_BYTES`.
pub const GROUPS_BYTES: u32 = 0x2000;

/// Bytes one ring slot occupies when the ring is placed: the widest argument
/// block the dispatcher path carries ([`RING_MAX_ARGS_WORDS`]), not the width
/// of the module that happens to install it.
///
/// The stride has to be the same for every module. It is what the host writes a
/// slot at and what the tile's B reads a slot's tag, generation and done words
/// at (`firmware/src/dispatch.rs`, `slot_at`), and B holds it from the
/// installation. A ring sized by the installing module's own width therefore
/// reads a *later* module's slot at the wrong offset the moment the two widths
/// differ: the tag lands where B does not look, and B reads a word from the
/// middle of a slot as the record's DRAM address (the card's `0x61e6` read,
/// `% 16 = 6`, against a program base aligned to zero).
///
/// tt-metal's launch-message ring is fixed for the same reason: `launch[8]`
/// holds one `launch_msg_t` struct whose size is a compile-time property of the
/// architecture, identical for every program, and the ring is never re-placed
/// or resized (`tt_metal/hw/inc/hostdev/dev_msgs.h:478,484-490`;
/// `tt_metal/impl/program/dispatch.cpp:2208-2221,2942-2948`).
pub const RING_SLOT_BYTES: u32 = slot_bytes(RING_MAX_ARGS_WORDS);

/// The device-wide ring's bytes: [`RING_DEPTH`] slots of [`RING_SLOT_BYTES`],
/// rounded so the dense program staging after it starts on a 64-byte boundary
/// (`DRAM_ALIGNMENT`: a DRAM read is congruent with its L1 destination mod 64,
/// and every program slot is placed off this base).
///
/// The argument width is checked, not used: a module wider than the ring takes
/// the host-started path and gets no ring at all. Both `compile` and the launch
/// compute the block from this one expression, so a module compiled before
/// another module installs cannot disagree with the ring the device holds.
pub const fn ring_bytes(args_words: u32) -> u32 {
    assert!(args_words <= RING_MAX_ARGS_WORDS);
    (RING_DEPTH * RING_SLOT_BYTES).next_multiple_of(64)
}

/// The ring's bytes measured from [`PROGRAM_AREA`], including the padding up
/// to [`ring_base`]. A module's block starts at `PROGRAM_AREA`, so this is the
/// room the ring takes from it; the launch and the compile agree on it.
pub const fn ring_extent(args_words: u32) -> u32 {
    (ring_base() as u32 - PROGRAM_AREA as u32) + ring_bytes(args_words)
}

/// Bytes the six programs occupy, packed from the block's base, each starting on
/// a 16-byte boundary (`runtime::Slots` packs them the same way).
pub fn packed_programs(sizes: &[usize]) -> Result<u32, ttStatus> {
    let mut at = 0u32;
    for words in sizes {
        let bytes = u32::try_from(*words)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
                eprintln!("libskamandros: {status}: a program of {words} words does not fit a byte count in a word");
                status
            })?;
        at = at
            .checked_add(bytes)
            .map(|end| end.div_ceil(16) * 16)
            .ok_or_else(|| {
                let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
                eprintln!("libskamandros: {status}: {at} bytes of programs already packed plus this program's {bytes} bytes overflow a word");
                status
            })?;
    }
    Ok(at)
}

/// Bytes of the dense staging block a module needs: the device-wide ring at the
/// block's base, then `max(`[`STAGE_MIN`]`, packed programs)`, then the fan-out
/// lists. The data arena starts immediately after, so the block is the module's
/// actual staging cost rather than a fixed reserve.
///
/// A module whose argument block is too wide for the ring (or whose interface
/// table is too wide for the pristine copy) does not use the dispatcher path;
/// `compile` still sizes its block without a ring.
pub fn program_block_bytes(
    sizes: &[usize],
    args_words: u32,
    iface_words: u32,
) -> Result<u32, ttStatus> {
    let programs = packed_programs(sizes)?;
    let dispatchable = args_words <= RING_MAX_ARGS_WORDS && iface_words <= IFACE_WORDS_MAX;
    let (ring, args) = if dispatchable {
        (u64::from(ring_extent(args_words)), 0)
    } else {
        // The host-started path keeps both argument arrays in the block, above
        // the dense programs and below the data arena.
        (0, 2 * u64::from(ARGS_BLOCK))
    };
    let staging = u64::from(STAGE_MIN.max(programs));
    u32::try_from(ring + u64::from(GROUPS_BYTES) + staging + args).map_err(|_| {
        let status = ttStatus::TT_ERROR_PROGRAM_AREA_SIZE;
        eprintln!(
            "libskamandros: {status}: {ring} bytes of ring plus {GROUPS_BYTES} bytes of fan-out lists, {staging} bytes of dense program staging and {args} bytes of host-started arguments overflow a word"
        );
        status
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The qsr model is a process-wide singleton, so every ignored test that
    /// boots a hart on the same tile takes this lock rather than relying on the
    /// harness's thread count.
    fn qsr_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// A generation at or above the firmware's setup bit collapses the setup
    /// run and the role run into one (`generation | SETUP_GENERATION ==
    /// generation`), and the role body then never runs: the card stalls with the
    /// unpack thread "done" and the reader blocked on a page nothing consumes.
    /// Both doors into the counter are closed: the seed never adopts a word at
    /// or above the bit, and the counter itself never issues one.
    #[test]
    fn a_generation_stays_below_the_firmware_setup_bit() {
        // The two markers this session's wedges carried, and a word that is
        // plainly not a generation.
        for leftover in [0xFFE4_03B8u32, 0xFE63_E2E4, u32::MAX] {
            let seeded = seed_floor(0, leftover);
            assert_eq!(
                seeded, 0,
                "a left-over word at or above the bit is not a generation"
            );
            assert!(next_generation_from(seeded) < SETUP_GENERATION);
        }
        // A real stale generation is still raised above, so a done word cannot
        // make the next wait pass early.
        assert_eq!(seed_floor(0, 7), 7);
        assert_eq!(seed_floor(9, 7), 9);
        assert_eq!(next_generation_from(7), 8);
        // And the counter wraps inside the allowed range instead of crossing it.
        assert_eq!(next_generation_from(SETUP_GENERATION - 1), 1);
        assert_eq!(next_generation_from(0), 1);
        for seq in [0u32, 1, 5, SETUP_GENERATION - 1] {
            assert!(next_generation_from(seq) < SETUP_GENERATION);
            assert_ne!(next_generation_from(seq), 0);
        }
    }

    /// A core that never saw the generation is not a slow body. Both used to
    /// reach one message that called them "a budget, not a wall clock", and the
    /// chunk suite's launch-path wedge was read for hours as a body that
    /// outran the budget.
    #[test]
    fn an_expired_wait_that_never_started_the_body_is_not_a_budget() {
        assert_eq!(classify_expiry(0, status::RUNNING), Expiry::NeverStarted);
        // Anything the firmware has moved past `RUNNING` is work in progress.
        assert_eq!(classify_expiry(0, status::DONE), Expiry::BodyOutranBudget);
        assert_eq!(
            classify_expiry(7, status::RUNNING),
            Expiry::BodyOutranBudget,
            "a partial word means the core did see the launch"
        );
        assert_eq!(
            classify_expiry(0, status::PANICKED),
            Expiry::BodyOutranBudget,
            "a panicked core is reported by its own path, not as never-started"
        );
        assert!(
            !Expiry::NeverStarted
                .why()
                .contains("budget, not a wall clock")
        );
        assert!(Expiry::BodyOutranBudget.why().contains("budget"));
    }

    #[test]
    fn a_second_handle_is_refused_while_the_first_owns_the_chip() {
        if std::env::var_os(LIB_PATH_ENV).is_none() {
            return;
        }
        let _guard = qsr_lock();
        let first = Device::open().expect("the simulator named by the environment");
        let refused = match Device::open() {
            Ok(_) => panic!("a second handle must not share the chip"),
            Err(status) => status,
        };
        assert_eq!(refused, ttStatus::TT_ERROR_DEVICE);
        drop(first);
        let _second = Device::open().expect("the claim is released with the first device");
    }

    /// A scratch card-state directory: the tests never read or write the real
    /// `/tmp/opencode`, so a wedged developer machine does not make them pass or
    /// fail.
    fn card_scratch(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("skam-device-card-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// The card open refuses a wedge marker and a left-behind session before it
    /// touches the chip, and refuses a run outside the wrapper.
    ///
    /// Every step here stops before `ChipClaim`/`Kmd::open`: the assertions keep
    /// a marker present whenever both environment variables are set, so a bug
    /// that reordered the checks would show up as a card access, which this test
    /// must never do.
    #[test]
    fn the_card_open_refuses_markers_and_an_unwrapped_run() {
        let _guard = qsr_lock();
        let dir = card_scratch("refuse");
        // SAFETY: the process-global environment is mutated under `qsr_lock`,
        // the lock every device test takes; each variable is restored below.
        unsafe {
            std::env::set_var(crate::card_state::DIR_ENV, &dir);
            std::env::set_var("TT_HARDWARE", "1");
            std::env::set_var(crate::card_state::WRAPPER_ENV, "1");
        }
        let state = crate::card_state::State::resolve();
        assert_eq!(state.dir(), dir.as_path(), "the scratch dir is used");
        state
            .write_wedge(&crate::card_state::WedgeStatus {
                wait: "the test's wait".into(),
                word: Some(0x4_152c),
                value: Some(0),
                generation: 903,
                tile: (1, 2),
                program: None,
                detail: Vec::new(),
                samples: vec![1, 2, 3],
            })
            .expect("marker");
        assert_eq!(
            Device::open_hardware().err(),
            Some(ttStatus::TT_ERROR_DEVICE_WEDGED),
            "a wedge marker refuses the card"
        );

        std::fs::remove_file(state.wedged_path()).expect("clear the marker by hand");
        std::fs::write(
            state.session_path(),
            format!("pid {}\nstarted 1795362000\n", std::process::id()),
        )
        .expect("session file");
        assert_eq!(
            Device::open_hardware().err(),
            Some(ttStatus::TT_ERROR_DEVICE_WEDGED),
            "a session whose process is still alive refuses the card"
        );
        std::fs::remove_file(state.session_path()).expect("clear the session by hand");

        // Nothing is left behind, so the next gate is the wrapper. `TT_HARDWARE`
        // is still set and the wrapper variable is removed: the open must stop
        // before the chip.
        // SAFETY: as above.
        unsafe { std::env::remove_var(crate::card_state::WRAPPER_ENV) };
        assert_eq!(
            Device::open_hardware().err(),
            Some(ttStatus::TT_ERROR_DEVICE),
            "a card run outside scripts/card_run.sh is refused"
        );
        // SAFETY: as above.
        unsafe {
            std::env::remove_var("TT_HARDWARE");
            std::env::remove_var(crate::card_state::DIR_ENV);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A simulator deadline is not a card wedge: the sim path writes no marker.
    ///
    /// This is the test the order asks for; the sim cannot wedge, so what it
    /// pins is the other half — `note_stall` is gated on the link, and a sim
    /// timeout must not poison the real card's marker.
    #[test]
    fn a_simulator_timeout_writes_no_card_marker() {
        if std::env::var_os(LIB_PATH_ENV).is_none() {
            return;
        }
        let _guard = qsr_lock();
        let dir = card_scratch("sim-timeout");
        // SAFETY: process-global, under `qsr_lock`, restored below. The device
        // is opened after the variable is set, so `note_stall` resolves here.
        unsafe { std::env::set_var(crate::card_state::DIR_ENV, &dir) };
        let mut device = Device::open().expect("the simulator named by the environment");
        // A word nothing writes: the sim's launch budget (400 000 simulated
        // cycles) expires after ~782 polls.
        let status = device
            .wait_for(PROGRESS, |_| false)
            .expect_err("no answer must time out");
        assert_eq!(status, ttStatus::TT_ERROR_FIRMWARE_TIMEOUT);
        assert!(
            !dir.join(crate::card_state::WEDGED_FILE).exists(),
            "the simulator must not write a card wedge marker"
        );
        assert!(
            !dir.join(crate::card_state::SESSION_FILE).exists(),
            "the simulator must not write a card session"
        );
        drop(device);
        // SAFETY: as above.
        unsafe { std::env::remove_var(crate::card_state::DIR_ENV) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A module wider than the dispatcher path's scratch still sizes a block:
    /// it takes the host-started path (both argument arrays in the block),
    /// so the firmware must not panic it at load. `load_module` used to
    /// refuse `args_words > 224` with panic code 24 (`code::ARGS_WORDS`,
    /// 0x18); that check is deleted and `fan_out`'s `FANOUT_ARGS` remains
    /// the guard for the path that actually uses the scratch.
    #[test]
    fn a_module_wider_than_the_ring_still_sizes_a_host_started_block() {
        // Half A of the split: 368 arg words, over RING_MAX_ARGS_WORDS.
        let bytes =
            program_block_bytes(&[10], 368, 8).expect("wide args take the host-started path");
        assert!(bytes > 0);
        // The dispatchable bound itself is unchanged: at the bound the ring
        // path applies.
        let _ = program_block_bytes(&[10], RING_MAX_ARGS_WORDS, 8).expect("at-bound args fit");
    }

    #[test]
    fn the_device_id_chooses_the_architecture() {
        assert_eq!(
            Architecture::from_device_id(DEVICE_ID_BLACKHOLE),
            Some(Architecture::Blackhole)
        );
        assert_eq!(
            Architecture::from_device_id(DEVICE_ID_QUASAR),
            Some(Architecture::Quasar)
        );
        assert_eq!(Architecture::from_device_id(0x401E), None);
        assert_eq!(Architecture::Blackhole.name(), "Blackhole");
        assert_eq!(Architecture::Quasar.name(), "Quasar");
        // The L1 bound follows the architecture: an access that fits one does
        // not necessarily fit the other.
        assert_eq!(Architecture::Blackhole.l1_size(), Blackhole::L1_SIZE);
        assert_eq!(Architecture::Quasar.l1_size(), Quasar::L1_SIZE);
        assert_ne!(
            Architecture::Blackhole.l1_size(),
            Architecture::Quasar.l1_size()
        );
    }

    #[test]
    fn quasar_names_its_whole_fixed_worker_grid() {
        use tt_isa::arch::quasar::noc::grid;
        let (tiles, columns) = fixed_worker_grid(&grid::WORKERS);
        assert_eq!(tiles.len(), 32);
        assert_eq!(columns, 8);
        assert_eq!(tiles.len() / columns, 4);
        assert_eq!(tiles[0], NocCoord::new(2, 2).unwrap());
        assert_eq!(tiles[31], NocCoord::new(9, 5).unwrap());
    }

    #[test]
    #[ignore]
    fn a_quasar_mover_boots_and_acknowledges_a_launch() {
        quasar_hart_boots_and_acknowledges(Core::Dm(0));
    }

    #[test]
    #[ignore]
    fn a_quasar_trisc_boots_and_acknowledges_a_launch() {
        quasar_hart_boots_and_acknowledges(Core::Math {
            engine: 0,
            trisc: 0,
        });
    }

    /// Boot one Quasar hart on a hand-encoded program that copies the launch
    /// generation into `ACK` and writes a marker into `RESULT`.
    ///
    /// The DM and TRISC paths differ in their reset register (64-bit inverted
    /// for a mover, 32-bit set-is-held for a TRISC) and their boot vector (a
    /// jump at L1 word 0 for a mover, a reset PC for a TRISC); the program and
    /// mailbox words are the same.
    fn quasar_hart_boots_and_acknowledges(core: Core) {
        use crate::riscv::{addi, jal, lui, lw, reg, sw};
        if std::env::var_os(LIB_PATH_ENV).is_none() {
            return;
        }
        let _guard = qsr_lock();
        let mut device = Device::open().expect("the simulator named by the environment");
        if device.arch() != Architecture::Quasar {
            return;
        }
        device.select(device.tile_at(0, 0).unwrap());
        let text = u64::from(Quasar::default_reset_pc(core).unwrap());
        // RV32's base integer forms, which RV64 also has: copy the generation
        // to ACK, write a marker to RESULT, spin.
        let program = [
            addi(reg::T0, reg::ZERO, quasar_mailbox::GENERATION as i32),
            lw(reg::T1, reg::T0, 0),
            addi(reg::T2, reg::ZERO, quasar_mailbox::ACK as i32),
            sw(reg::T1, reg::T2, 0),
            addi(reg::T0, reg::ZERO, quasar_mailbox::RESULT as i32),
            lui(reg::T1, 0xCAFEF),
            addi(reg::T1, reg::T1, 0x00D),
            sw(reg::T1, reg::T0, 0),
            jal(reg::ZERO, 0),
        ];
        let bytes: Vec<u8> = program.iter().flat_map(|w| w.to_le_bytes()).collect();
        device.l1_write(text, &bytes).unwrap();
        device.quasar_start_at(core, text).unwrap();
        device
            .quasar_prepare(text as u32, program.len() as u32, 0)
            .unwrap();
        let generation = device.quasar_start().unwrap();
        device.quasar_set_reset(core, false).unwrap();
        device.quasar_await(generation).unwrap();
        assert_eq!(device.read32(quasar_mailbox::RESULT).unwrap(), 0xCAFE_F00D);
        device.quasar_set_reset(core, true).unwrap();
    }

    /// The whole movement path on this chip, end to end: a mover reads a DRAM
    /// page into L1 through the read command buffer, writes it to a second DRAM
    /// page through the write buffer, waits for both to be acknowledged, and
    /// publishes the launch generation.
    ///
    /// This is what a Quasar reader and writer will be built from; it runs the
    /// words [`crate::quasar_mover::Mover`] emits, not a hand-written program.
    #[test]
    #[ignore]
    fn a_quasar_mover_moves_dram_through_l1_with_rocc() {
        use crate::quasar_mover::{Mover, Target};
        use tt_isa::arch::quasar::noc::Endpoint;
        if std::env::var_os(LIB_PATH_ENV).is_none() {
            return;
        }
        let _guard = qsr_lock();
        let mut device = Device::open().expect("the simulator named by the environment");
        if device.arch() != Architecture::Quasar {
            return;
        }
        let tile = device.tile_at(0, 0).unwrap();
        device.select(tile);
        let input = device.alloc_dram(4096).unwrap();
        let output = device.alloc_dram(4096).unwrap();
        let host: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(29) ^ (i >> 2)) as u8)
            .collect();
        device.dram_write(input, &host).unwrap();

        let target = |address: u64| {
            let channel = u8::try_from(address / QUASAR_CHANNEL_BYTES).unwrap();
            let offset = address % QUASAR_CHANNEL_BYTES;
            let endpoint = QuasarDram::FULL.channel(channel).unwrap().preferred();
            Endpoint {
                x: endpoint.x(),
                y: endpoint.y(),
                addr: offset,
            }
        };

        let stage = 0x2000;
        let mut mover = Mover::new((tile.x(), tile.y()));
        mover
            .read(Target::Remote(target(input)), stage, 4096)
            .unwrap();
        mover.await_quiet();
        mover
            .write(stage, Target::Remote(target(output)), 4096)
            .unwrap();
        mover.await_quiet();
        mover.acknowledge(
            quasar_mailbox::GENERATION as u32,
            quasar_mailbox::ACK as u32,
        );
        mover.spin();

        let text = u64::from(Quasar::default_reset_pc(Core::Dm(0)).unwrap());
        let bytes: Vec<u8> = mover.words().iter().flat_map(|w| w.to_le_bytes()).collect();
        device.l1_write(text, &bytes).unwrap();
        device.quasar_start_at(Core::Dm(0), text).unwrap();
        device
            .quasar_prepare(text as u32, mover.words().len() as u32, 0)
            .unwrap();
        let generation = device.quasar_start().unwrap();
        device.quasar_set_reset(Core::Dm(0), false).unwrap();
        device.quasar_await(generation).unwrap();
        device.quasar_set_reset(Core::Dm(0), true).unwrap();

        let mut back = vec![0u8; 4096];
        device.dram_read(output, &mut back).unwrap();
        assert_eq!(back, host, "the mover copied the page through L1");
    }

    #[test]
    fn each_architecture_resolves_its_dram_table() {
        let quasar = DramModel::Quasar(QuasarDram::FULL);
        assert_eq!(quasar.channel_bytes(), 1 << 30);
        assert_eq!(quasar.enabled_mask(), 0b11);
        assert_eq!(quasar.channels(), vec![0, 1]);
        assert_eq!(quasar.endpoint(0), Some(NocCoord::new(2, 7).unwrap()));
        assert_eq!(quasar.endpoint(1), Some(NocCoord::new(4, 0).unwrap()));
        assert_eq!(quasar.endpoint(2), None);

        let blackhole = DramModel::Blackhole(BlackholeDram::FULL);
        assert_eq!(blackhole.channel_bytes(), BLACKHOLE_CHANNEL_BYTES);
        assert_eq!(blackhole.enabled_mask(), 0xFF);
        assert_eq!(blackhole.channels(), (0..8).collect::<Vec<u8>>());
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn every_image_is_present_and_linked_where_it_is_loaded() {
        for (name, bytes) in all_images() {
            assert!(!bytes.is_empty(), "{name} is empty");
        }
        let [t0, t1, t2] = ROLES;
        assert_eq!(t0.0, Core::T0);
        assert_eq!(t1.0, Core::T1);
        assert_eq!(t2.0, Core::T2);
        for (i, (_, bytes, at)) in ROLES.iter().enumerate() {
            assert_eq!(
                *at,
                tt_isa::arch::blackhole::l1::roles::BASE[i],
                "role {i} is loaded at its slot"
            );
            assert!(
                bytes.len() as u64 <= tt_isa::arch::blackhole::l1::roles::SLOT,
                "role {i} is {} bytes for a {} byte slot",
                bytes.len(),
                tt_isa::arch::blackhole::l1::roles::SLOT
            );
        }
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn the_executor_images_are_written_once_and_replicated_before_a_worker_is_released() {
        // ttsim only: the card's reopen is the oracle for this path, and the
        // simulator is where the copy's shape is exercised without one.
        if std::env::var_os(LIB_PATH_ENV).is_none() {
            return;
        }
        let _guard = qsr_lock();
        let mut device = Device::open().expect("the simulator named by the environment");
        if device.arch() != Architecture::Blackhole {
            return;
        }
        let source = device.tile_at(0, 0).unwrap();
        let workers: Vec<NocCoord> = [(1, 0), (0, 1), (1, 1)]
            .iter()
            .map(|&(x, y)| device.tile_at(x, y).unwrap())
            .collect();
        device.note_executor_images(source, &workers);
        use tt_isa::arch::blackhole::l1::roles;
        let images: [(u64, &[u8]); 5] = [
            (tt_isa::arch::blackhole::dm::IMAGE_BASE, EXEC_B),
            (roles::BASE[0], EXEC_ROLES[0].1),
            (roles::BASE[1], EXEC_ROLES[1].1),
            (roles::BASE[2], EXEC_ROLES[2].1),
            (tt_isa::arch::blackhole::dm::nc::IMAGE_BASE, EXEC_NC),
        ];
        let image_bytes: u64 = images.iter().map(|(_, bytes)| bytes.len() as u64).sum();

        // The dispatcher's boot writes the bytes once and copies them.
        device.select(source);
        let before = device.host_l1_bytes();
        device
            .start_executors()
            .expect("the dispatcher boots and copies the images");
        let written = device.host_l1_bytes() - before;

        // Complete before any enable: no worker's cores have been touched, yet
        // every byte of every image is already in its L1, exactly as the source
        // holds it.
        for &worker in &workers {
            device.select(worker);
            for &(at, bytes) in &images {
                assert_eq!(bytes.len() % 4, 0);
                for (i, word) in bytes.chunks_exact(4).enumerate() {
                    let want = u32::from_le_bytes(word.try_into().unwrap());
                    let got = device.read32(at + 4 * i as u64).unwrap();
                    assert_eq!(
                        got,
                        want,
                        "tile ({}, {}) word {i} of the image at {at:#x} is not the source's",
                        worker.x(),
                        worker.y()
                    );
                }
            }
        }

        // Exactly once: the host wrote the image set on the source, and no
        // second copy came through the host window.
        assert!(
            written >= image_bytes,
            "the source boot wrote {written} bytes for {image_bytes} bytes of images"
        );
        assert!(
            written < 2 * image_bytes,
            "the host wrote {written} bytes for {image_bytes} bytes of images, which is more than once"
        );
        // A worker's enable is reset state only; its image is the dispatcher's.
        let before = device.host_l1_bytes();
        device
            .start_executors()
            .expect("the worker boots on its copied image");
        let config = device.host_l1_bytes() - before;
        assert!(
            config < 1024,
            "releasing a worker wrote {config} bytes: its image came through the host, not the NoC"
        );
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn the_worker_rectangles_cover_a_harvested_grid_once_without_the_source() {
        use tt_isa::arch::blackhole::noc::grid::Tensix;
        let tensix = Tensix::from_enabled_column_count(12).unwrap();
        let tiles: Vec<NocCoord> = tensix.tiles().collect();
        let source = tensix.tiles().find(|t| t.x() == 1 && t.y() == 2).unwrap();
        let workers: Vec<NocCoord> = tiles.into_iter().filter(|t| *t != source).collect();
        let rects = worker_rectangles(&workers);
        let mut seen = 0u32;
        for &[x0, y0, x1, y1] in &rects {
            assert!(x0 <= x1 && y0 <= y1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let tile = NocCoord::new(x, y).unwrap();
                    assert_ne!(tile, source, "the source is in a multicast rectangle");
                    assert!(
                        workers.contains(&tile),
                        "rectangle tile ({x}, {y}) is not a worker"
                    );
                    seen += 1;
                }
            }
        }
        assert_eq!(
            seen as usize,
            workers.len(),
            "the rectangles overlap or miss a worker"
        );
        // The two DRAM columns (8 and 9) split the twelve into 1..=7 and 10..=14;
        // the source's row splits the first run again where its own x is
        // missing. The far run never splits, so three rectangles, and no
        // multicast across the hole.
        assert_eq!(rects.len(), 3, "{rects:?}");
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn the_executor_is_the_image_the_mailbox_starts() {
        // The executor is linked at T0's reset PC, which `link.x` also uses for the
        // images loaded through a plain reset.
        assert_eq!(
            LOAD_ADDRESS,
            u64::from(Blackhole::default_reset_pc(Core::T0).unwrap())
        );
        assert!(!EXEC_B.is_empty());
    }
}
