//! On-card launch fan-out: RISCV B of one tile starts every other tile's B
//! across the NoC, so a repeat launch costs the host one store and one poll.
//!
//! Before the fan-out sits the command ring: one slot per generation in the
//! dispatcher's kernel config block, holding that generation's reader and writer
//! argument arrays, a generation word and a done word. The host fills the next
//! slot and returns; B consumes the slot with the smallest generation greater
//! than the one it last ran, points every role at that slot's arrays, runs it,
//! and writes the slot's done word. tt-metal's shape is the same: a
//! `CQPrefetchCmd`/`CQDispatchCmd` ring consumed by `dispatch_s`, with a
//! completion queue behind it (`tt_metal/impl/dispatch/kernels/cq_commands.hpp`,
//! `command_queue_common.hpp`). The ring queues; it never overlaps two
//! generations on a tile, so the per-launch bodies below stay serial.
//!
//! tt-metal's dispatcher core does this from `cq_dispatch`: a go-signal
//! multicast wakes the workers (`process_go_signal_mcast_cmd`,
//! `tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:1187`) and each worker's
//! launch message names the text, the length and its arguments. This is the
//! same shape with the grid's multicast rectangles (a unicast for a one-tile
//! run) -- the write path is a NoC write of this tile's L1 to the workers' L1 --
//! and the workers' completion is tt-metal's own: each posts one inline write
//! that increments the dispatcher's overlay stream register
//! (`notify_dispatch_core_done`, `tt_metal/hw/inc/internal/firmware_common.h:257`),
//! which the dispatcher polls (`wait_worker_completion`,
//! `tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:1078`).
//!
//! # The descriptor
//!
//! Everything the fan-out needs is staged in RISCV B's dump block, which its
//! executor never writes: the executor has no `Dst` to dump, and the host
//! stages the same block for the first launch. `src/runtime.rs` holds the
//! matching field numbers (`DESC_*`) and stages the block; the two must be
//! changed together.
//!
//! Per launch, a tile's B, in this order:
//!
//! 0. points every role at the generation's ring slot ([`point_roles`]) and
//!    makes the generation its own, so the fan-out hands it to the workers;
//! 1. if it is the dispatcher, writes every worker's argument blocks and then
//!    its generation (`fan_out`);
//! 2. installs the CB interface from its own template, which is what tt-metal's
//!    worker firmware does in `setup_local_cb_read_write_interfaces`, so the
//!    table is not part of the launch message;
//! 3. runs the semaphore setup on T0 if the module has one, as BRISC
//!    initialises the semaphores before it releases the TRISCs;
//! 4. starts its own subordinates (`corpus::run_exec`), joins them and, as the
//!    dispatcher, joins the workers that have reported (`join_workers`);
//! 5. reports to the dispatcher if one started it, and then acknowledges the
//!    host -- in that order, so a report is never still in flight when the host
//!    sees the `ACK` and starts the next launch.

use crate::corpus::fail_in;
use crate::{l1_read32, l1_write32, noc, publish};
use core::ptr::{read_volatile, write_volatile};
use tt_isa::arch::blackhole::mailbox::launch::Mailbox;
use tt_isa::arch::blackhole::mailbox::{self, DUMP_ROW_WORDS, status};
use tt_isa::arch::blackhole::noc::niu::{self, Command, Endpoint, Niu, TxnId};

/// The fan-out's own transaction ID: B's mover uses [`tt_isa::arch::blackhole::dm::TXN_B`] and
/// NC's [`tt_isa::arch::blackhole::dm::TXN_NC`], and no request of one ID can be mistaken for
/// another's when the counters are drained.
const TXN: TxnId = match TxnId::new(5) {
    Some(t) => t,
    None => panic!(),
};

/// The image copy's unicast requests, and its multicasts. Two IDs, not one:
/// a multicast leaves its own ID's outstanding counter at `1 - recipients`
/// (`tt_isa::…::niu::reqs_outstanding`'s doc), so a unicast issued later under
/// the same ID would make [`noc::issue`]'s in-flight room poll that counter for
/// a zero it never reaches. The completion both paths wait on is the NIU-wide
/// write acknowledgement count, not either ID's counter.
const TXN_IMAGES: TxnId = match TxnId::new(6) {
    Some(t) => t,
    None => panic!(),
};

/// The download list's ID must be disjoint from the dispatcher's
/// (`dispatch.rs` uses 5 for program reads and 6 for image unicasts, and 0
/// for untagged dispatch multicasts) and from the mover's two
/// (`tt_isa::…::dm::TXN_B`/`TXN_NC`): the generation's `noc::reset` clears
/// every ID's counter, so a shared ID is the underflow wedge class.
const _: () = assert!(
    tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != 5
        && tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != 6
        && tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != 0
        && tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != tt_isa::arch::blackhole::dm::TXN_B
        && tt_isa::arch::blackhole::dm::TXN_DOWNLOAD != tt_isa::arch::blackhole::dm::TXN_NC
);

/// Issue one request of the fan-out. NoC #0 alone: alternating the two NoCs
/// measured four times slower on card 0 (fan-out 9.6 us -> 41.0 us at 120
/// tiles), which is a cost of this card's NoC #1 for L1-to-L1 writes, not
/// something to build on.
///
/// `inline(always)`: out of line this costs three times the issue (38.9 us
/// against 9.6 us of fan-out at 120 tiles), because the per-request register
/// writes stop being folded into the loop.
#[inline(always)]
fn issue(cmd: &Command, me: (u8, u8)) -> bool {
    noc::issue(Niu::Noc0, cmd, me, TXN).is_ok()
}

/// Wait until the fan-out's requests have completed.
fn drain() {
    noc::wait(TXN);
}

// The setup run's generation is the launch's with this bit set, so T0 sees a
// value different from both the role generation that follows and the one the
// previous launch acknowledged. The host keeps its generations below the bit.
use crate::wire::SETUP_GENERATION;

// The descriptor's fields are the wire layout (`crate::wire`), shared with the
// host that stages the block.
pub use crate::wire::{
    DESC_ARGS_WORDS as ARGS_WORDS, DESC_BLOCKS as BLOCKS, DESC_COORDS as COORDS, DESC_DISPATCHER as DISPATCHER, DESC_IFACE_ADDR as IFACE_ADDR,
    DESC_IFACE_WORDS as IFACE_WORDS, DESC_MODULE_ID as MODULE_ID, DESC_PROGRAM_BASE as PROGRAM_BASE, DESC_RECORD_HI as RECORD_HI, DESC_RECORD_LO as RECORD_LO,
    DESC_RESIDENT_HI as RESIDENT_HI, DESC_RESIDENT_LO as RESIDENT_LO, DESC_RING_BASE as RING_BASE, DESC_RING_DEPTH as RING_DEPTH, DESC_RING_RPTR as RING_RPTR,
    DESC_RING_STRIDE as RING_STRIDE, DESC_RING_WRITER_OFFSET as RING_WRITER_OFFSET, DESC_SETUP_ADDR as SETUP_ADDR, DESC_SETUP_WORDS as SETUP_WORDS,
    DESC_WRITER_OFFSET as WRITER_OFFSET,
};

// --- the DRAM record, shared with `src/program_cache.rs` -------------------
// The record's words are the wire layout (`crate::wire`), shared with the host
// that writes the record. The programs and the interface table follow the
// header, each at a 16-byte boundary, and the header names every one's offset
// and L1 address.
use crate::wire::{
    FLAG_READER, FLAG_WRITER, H_ARGS_WORDS, H_BODY_BYTES, H_COORDS, H_ENABLES, H_FLAGS, H_ID, H_IFACE_ADDR, H_IFACE_OFFSET, H_IFACE_WORDS, H_MAGIC,
    H_MAP_OFFSET, H_MAP_WORDS, H_PROG_L1, H_PROG_OFFSET, H_PROG_WORDS, H_RECORD_BYTES, H_RING_WRITER, H_SETUP_L1, H_SETUP_WORDS, H_VERSION,
};
pub use crate::wire::{RECORD_BODY_START, RECORD_HEADER_WORDS, RECORD_MAGIC, RECORD_VERSION};

/// No slot: the generation the host wrote to B's mailbox itself, or a module
/// whose launches do not use the ring.
pub const RING_NONE: u32 = u32::MAX;

/// Distinct panic codes for this module's own checks.
///
/// The architecture's codes (`tt_isa::…::mailbox::panic_code`: 1 `EXPLICIT`, 2
/// `ARITHMETIC`, 3 `GATHERING_STILL_ON`) name a class, not a site, so every
/// refusal here used to write 1 and a card run said *that* a check fired, not
/// *which*. These are above 0x10 and below the architecture's range, and the
/// host prints the meaning beside the number (`src/device.rs`, "panic code");
/// the two tables must change together.
pub mod code {
    /// A NoC read in [`super::dram_read`] did not issue (`check_copy` refused
    /// it: source and destination not congruent mod 16, or a length of zero or
    /// more than 16 KiB after the split).
    pub const READ: u32 = crate::wire::PANIC_READ;
    /// The word `load_module` read at the record's header is not
    /// [`super::RECORD_MAGIC`].
    pub const HEADER_MAGIC: u32 = 0x11;
    /// The record's header version is not [`super::RECORD_VERSION`].
    pub const HEADER_VERSION: u32 = 0x12;
    /// The record's header size word is past the cap (4 MiB).
    pub const HEADER_BYTES: u32 = 0x13;
    /// A program in the record is longer than `mailbox::MAX_WORDS`.
    pub const PROGRAM_WORDS: u32 = 0x14;
    /// The staging base plus a program's relative address overflowed.
    pub const PROGRAM_OVERFLOW: u32 = 0x15;
    /// A program's record offset is not `RECORD_BODY_START + its L1 offset`.
    pub const PROGRAM_OFFSET: u32 = 0x1e;
    /// A program's L1 range is outside the program area (`program_fits`).
    pub const PROGRAM_FITS: u32 = 0x16;
    /// The staging base plus the setup program's relative address overflowed.
    pub const SETUP_OVERFLOW: u32 = 0x17;
    /// The record's interface table is wider than the block holds.
    pub const IFACE_WORDS: u32 = 0x19;
    /// The pristine interface table's L1 range is outside the block.
    pub const IFACE_FITS: u32 = 0x1a;
    /// `install_iface` has no pristine table to install from, or a table wider
    /// than the block holds.
    pub const INSTALL_IFACE: u32 = 0x1b;
    /// The setup program on T0 panicked.
    pub const SETUP_PANIC: u32 = 0x1c;
    /// The fan-out's argument width is wider than its scratch block.
    pub const FANOUT_ARGS: u32 = 0x1d;
    /// A worker's argument block did not issue.
    pub const FANOUT_BLOCK: u32 = 0x1e;
    /// The workers' slot-and-tag write did not issue.
    pub const FANOUT_TAG: u32 = 0x1f;
    /// A worker's generation write did not issue.
    pub const FANOUT_GENERATION: u32 = 0x20;
    /// The staged executor-image plan is not one B can honour: it does not fit
    /// the scratch, or names more images than [`super::PLAN_MAX_IMAGES`].
    pub const REPLICATE_PLAN: u32 = 0x21;
    /// An image in the plan is empty, longer than one NoC request, or not
    /// 16-byte aligned.
    pub const REPLICATE_IMAGE: u32 = 0x22;
    /// A unicast image write did not issue, or a multicast rectangle is empty.
    pub const REPLICATE_ISSUE: u32 = 0x23;
    /// The record's coordinate map does not fit the module's L1 table, or the
    /// map's name for a tile in the launch's grid is zero.
    pub const MAP_FITS: u32 = 0x24;
    /// The dispatcher's fan-out pass has no map or an empty grid.
    pub const MAP_PASS: u32 = 0x25;
    /// The map's name for a tile the launch's grid names is zero.
    pub const MAP_TILE: u32 = 0x26;
    // 0x27 was slot_tag's garbage-tag fail-fast; it now reports invalid to
    // its caller instead of panicking (phantom slots before first install).
}

// --- the regions of the same block ------------------------------------------

/// Words the interface table may hold: every CB of eight words.
///
/// 192 CBs is ours, not tt-metal's `NUM_CIRCULAR_BUFFERS` (64 on Blackhole):
/// the table is a firmware array (`riscv::cb::COUNT`), so the cap is a
/// firmware constant, and a fused body needs one entry a page copy
/// (`gdn_fused`'s four-stage linear block is 130: 127 declared and 3 the
/// lowering stages). Two tables of 192 entries of eight words are 12 KiB of L1
/// against 4.
pub const IFACE_CAPACITY: u32 = 192 * 8;
/// The patched argument block the fan-out writes from, one block at a time.
///
/// It is in B's dump block, after the descriptor's 24 words and before the
/// block's completion word, which is what sizes [`SCRATCH_CAPACITY`]: the block is
/// `DUMP_MAX_ROWS` x `DUMP_ROW_WORDS` = 256 words, so 24 + 224 = 248 leaves the
/// completion word at 248 and the last eight words unused. B's dump rows are
/// never used for `Dst` dumps here (`dump_row_count` is zero), so the rows the
/// scratch needs are free.
pub use crate::wire::IMAGE_PLAN_AT as SCRATCH_AT;
/// Where B leaves the proof that the executor images reached every tile: the
/// host's `start_executors` polls it before it releases a worker's cores.
///
/// It shares the block with nothing: the descriptor ends at 23, the scratch at
/// 247, the completion word at 248, the refused read's record at 249..252 and
/// `RING_RPTR` at 254, so this is the last free word.
pub use crate::wire::IMAGE_READY_AT as IMAGES_READY;

// --- the executor-image plan ------------------------------------------------
//
// The host writes the five executor images once, on the tile whose B is the
// dispatcher (`src/device.rs`, `start_executors`), and stages this plan beside
// the descriptor before it releases that B. B copies the images to every other
// tile over the NoC, then publishes `IMAGES_READY`. That is tt-metal's shape:
// the dispatcher core writes each worker's kernel binary and the host waits for
// the write barrier before it sends the go signal
// (`tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:857-960`,
// `tt_metal/impl/program/dispatch.cpp:2414-2417`).
//
// The plan lives in [`SCRATCH_AT`], which no launch reads before its first
// fan-out overwrites it: replication runs once, at boot.

/// The plan's magic word: present means "B, copy these images before you idle".
pub use crate::wire::IMAGE_PLAN_MAGIC as REPLICATE_MAGIC;
/// The value B leaves in [`IMAGES_READY`] once every acknowledgement has come
/// back. Distinct from zero and from any stale value a previous process left.
pub use crate::wire::IMAGE_READY_MAGIC as IMAGES_READY_MAGIC;
/// Words of the plan before the images and the rectangles: magic, rectangles,
/// images.
const PLAN_HEADER_WORDS: u32 = 3;
/// The most images one plan may carry. The host stages five; the cap is what
/// fits the scratch beside the rectangles.
const PLAN_MAX_IMAGES: u32 = 8;
// The scratch's size and the refused read's record are the block's layout,
// shared with the host that reads them (`crate::wire`).
pub use crate::wire::{READ_AT, READ_DONE, READ_KIND, READ_LEN, READ_TO, SCRATCH_CAPACITY};
// The scratch and the refused read's record must stay inside B's dump block.
const _: () = assert!(READ_KIND < mailbox::DUMP_MAX_ROWS * mailbox::DUMP_ROW_WORDS);

// The head's words are the wire layout; these are their indices in the block.
use crate::wire::{ARG_IFACE, ARG_RECORD_HI, ARG_RECORD_LO, ARG_TILE};

fn at(mb: Mailbox, k: u32) -> u32 {
    mb.dump_offset(k / DUMP_ROW_WORDS, k % DUMP_ROW_WORDS) as u32
}

fn get(mb: Mailbox, k: u32) -> u32 {
    // SAFETY: fixed word `k` of this tile's own dump block; the host stages it
    // before the generation that starts this run.
    unsafe { l1_read32(u64::from(at(mb, k))) }
}

fn put(mb: Mailbox, k: u32, value: u32) {
    // SAFETY: as `get`, and the block is B's own L1.
    unsafe { l1_write32(u64::from(at(mb, k)), value) };
}

fn endpoint(packed: u32) -> (u8, u8) {
    (packed as u8, (packed >> 8) as u8)
}

// --- copying the executor images -------------------------------------------

/// One NIU #0 register, as this core's own address space names it.
fn nreg(offset: u64) -> *mut u32 {
    (Niu::Noc0.base() + offset) as *mut u32
}

/// The NIU's cumulative write-acknowledgement count: one per unicast write and
/// one per multicast recipient (`tt_isa::…::niu::WR_ACK_RECEIVED`). This is the
/// primitive tt-metal's `noc_async_write_barrier` compares a software target
/// against (`noc_nonblocking_api.h:750-751,873-883`), and the per-ID
/// `REQS_OUTSTANDING` level cannot stand in for it: it is zero before the just
/// issued request is counted, so a poll for zero returns early. That is the
/// early-freeing bug the writer's page fence was changed to this counter for.
fn wr_acks() -> u32 {
    // SAFETY: a read-only NIU counter.
    unsafe { read_volatile(nreg(niu::WR_ACK_RECEIVED)) }
}

/// The untagged transaction ID every dispatch multicast and its source-reuse
/// fence use: tt-metal's multicast is untagged (`noc.h`, `async_write_multicast`:
/// "Mcasts with transaction id are not supported yet") and its fence polls
/// `NIU_MST_WRITE_REQS_OUTGOING_ID(0)` (`wait_write_sources_read`,
/// `mcast_pipe.inl:99` / `pipe_common.hpp:21-31`).
const TXN_UNTAGGED: TxnId = match TxnId::new(0) {
    Some(t) => t,
    None => panic!(),
};

/// One multicast write of this tile's L1 at `src` to every tile of `rect` at
/// `dst`. The initiator registers are tt-metal's dispatch multicast fast write
/// (`noc_write_init_state` / `noc_write_with_state`,
/// `noc_nonblocking_api.h:2177,2263`; `cq_noc_async_write_init_state`,
/// `cq_common.hpp:367-385`), laid out as the compiler's
/// `lower::emit_mcast_request` lays them out: the far corner in the low half
/// of the rectangle word and the near corner in the high
/// (`NOC_MULTICAST_COORD`, `noc/noc_parameters.h:348-350`),
/// `BRCST_PACKET | PATH_RESERVE | RESP_MARKED` and the dispatch multicast
/// class on the static virtual channel (`NOC_DISPATCH_MULTICAST_WRITE_VC` = 5,
/// `dataflow_api_common.h:64`). `BRCST_XY` stays zero — an x-major tree — since
/// it picks the tree's shape, not its recipients, and ttsim refuses the bit.
///
/// `linked` carries tt-metal's payload→flag ordering: a linked write joins the
/// multicast sequence and an unlinked write terminates it, completing in order
/// at every destination of the same VC (`noc.h:23-29`,
/// `mcast_pipe.inl:240-250,274-292`). The payload is written untagged and
/// followed by the source-reuse fence in [`drain_writes`].
#[inline(never)]
fn mcast(src: u32, dst: u32, len: u32, rect: u32, me_hi: u32, linked: bool) {
    use niu::initiator::*;
    /// `CMD_WR | RESP_MARKED | BRCST_PACKET | (linked) | VC_STATIC |
    /// PATH_RESERVE | STATIC_VC(5)`.
    let ctrl_word: u32 =
        2 | (1 << 4) | (1 << 5) | if linked { 1 << 6 } else { 0 } | (1 << 7) | (1 << 8) | (5 << 13);
    // SAFETY: initiator 0's registers; the command is not touched while its
    // `CMD_CTRL` low bit reads 1 (`MemoryMap.md`).
    unsafe {
        while read_volatile(nreg(CMD_CTRL)) & 1 != 0 {}
        write_volatile(nreg(TARG_ADDR_LO), src);
        write_volatile(nreg(TARG_ADDR_MID), 0);
        write_volatile(nreg(TARG_ADDR_HI), me_hi);
        write_volatile(nreg(RET_ADDR_LO), dst);
        write_volatile(nreg(RET_ADDR_MID), 0);
        write_volatile(nreg(RET_ADDR_HI), rect);
        write_volatile(nreg(PACKET_TAG), 0);
        // `noc.c:238-241`: exclude mask zeroed before every multicast.
        write_volatile(nreg(BRCST_EXCLUDE), 0);
        write_volatile(nreg(CTRL), ctrl_word);
        write_volatile(nreg(AT_LEN_BE), len);
        write_volatile(nreg(AT_DATA), 0);
        write_volatile(nreg(CMD_CTRL), 1);
        // `Counters.md:42-43`: a later counter read must not overtake the issue.
        let _ = read_volatile(nreg(CMD_CTRL));
    }
}

/// Wait until every untagged write issued by this core has left the NIU (its
/// L1 source has been read). This is tt-metal's `wait_write_sources_read`
/// (`pipe_common.hpp:21-31`): on Blackhole `async_writes_flushed<TXN_ID>({trid
/// = 0})` polls `NIU_MST_WRITE_REQS_OUTGOING_ID(0) == 0`
/// (`noc_nonblocking_api.h:754`), read after `CMD_CTRL` so the counter read
/// cannot overtake the issue (`Counters.md:42-43`). It is not the write-ack
/// drain: leaving the NIU says nothing about the destination answering.
fn drain_writes() {
    let outgoing = niu::write_reqs_outgoing(TXN_UNTAGGED);
    loop {
        // SAFETY: read-only NIU registers of this core's NIU #0.
        unsafe {
            let _ = read_volatile(nreg(niu::initiator::CMD_CTRL));
            if read_volatile(nreg(outgoing)) == 0 {
                break;
            }
        }
        publish();
    }
}

/// Tile count of a multicast rectangle word. tt-metal's
/// `NOC_MULTICAST_COORD` (`noc/noc_parameters.h:348-350`) puts the far corner
/// in the low half and the near corner in the high half:
/// `x_end | y_end << 6 | x_start << 12 | y_start << 18`.
fn rect_tiles(rect: u32) -> u32 {
    let x_end = rect & 0x3F;
    let y_end = (rect >> 6) & 0x3F;
    let x_start = (rect >> 12) & 0x3F;
    let y_start = (rect >> 18) & 0x3F;
    if x_end < x_start || y_end < y_start {
        return 0;
    }
    (x_end - x_start + 1) * (y_end - y_start + 1)
}

/// Copy the five executor images to every other tile of the grid, once: the
/// host staged them here with the plan, and this tile is the dispatcher.
///
/// tt-metal's dispatcher writes each worker's binary over the NoC and the go
/// signal follows a write barrier (`tt_metal/impl/program/dispatch.cpp:2414-2417`,
/// `cq_dispatch.cpp:1106-1108`); this is the same order with the plan as the
/// command and [`IMAGES_READY`] as the go the host waits for. The wait is on
/// [`wr_acks`], not on a transaction ID's level: a multicast leaves its ID's
/// counter at `1 - recipients`, and the level is zero before the issue is
/// counted.
pub fn replicate_images(mb: Mailbox) {
    if get(mb, SCRATCH_AT) != REPLICATE_MAGIC {
        return;
    }
    let rects = get(mb, SCRATCH_AT + 1);
    let images = get(mb, SCRATCH_AT + 2);
    if images == 0 || images > PLAN_MAX_IMAGES || PLAN_HEADER_WORDS + 2 * images + rects > SCRATCH_CAPACITY {
        fail_in(mb, code::REPLICATE_PLAN);
    }
    // This tile's coordinate from its own NIU, not the descriptor's `SELF`:
    // the descriptor is staged after the executors start, so at this boot it
    // still holds the previous process's words.
    let me = crate::noc::me(Niu::Noc0);
    let me_hi = u32::from(me.0) | (u32::from(me.1) << 6);
    // Seeded before the first issue, advanced beside each: the target is ahead
    // of the hardware counter until every acknowledgement has arrived.
    let mut target = wr_acks();
    for r in 0..rects {
        let rect = get(mb, SCRATCH_AT + PLAN_HEADER_WORDS + 2 * images + r);
        let dests = rect_tiles(rect);
        if dests == 0 {
            fail_in(mb, code::REPLICATE_ISSUE);
        }
        for i in 0..images {
            let at = get(mb, SCRATCH_AT + PLAN_HEADER_WORDS + 2 * i);
            let len = get(mb, SCRATCH_AT + PLAN_HEADER_WORDS + 2 * i + 1);
            if len == 0 || len > niu::MAX_REQUEST_BYTES || at % 16 != 0 {
                fail_in(mb, code::REPLICATE_IMAGE);
            }
            if dests == 1 {
                // A rectangle of one tile is a unicast: tt-metal sends a
                // single-core kernel group's binary the same way
                // (`ProgramBinaryCommandGenerator`, `program/dispatch.cpp:1735-1785`).
                let to = Endpoint { x: ((rect >> 12) & 0x3F) as u8, y: ((rect >> 18) & 0x3F) as u8, addr: at };
                if noc::issue(Niu::Noc0, &Command::Write { from_local: at, to, len }, me, TXN_IMAGES).is_err() {
                    fail_in(mb, code::REPLICATE_ISSUE);
                }
                target = target.wrapping_add(1);
            } else {
                mcast(at, at, len, rect, me_hi, false);
                target = target.wrapping_add(dests);
            }
        }
    }
    // Every acknowledgement, not merely "accepted": an L1 written half-way is
    // the image the worker would fetch. The comparison is wrap-safe because
    // both sides are 32-bit counters that wrap together.
    loop {
        publish();
        if wr_acks() == target {
            break;
        }
    }
    // A multicast leaves its ID's outstanding counter at `1 - recipients`, and
    // nothing polls it: the next generation's `crate::noc::reset` clears every
    // ID before the fan-out runs (`lib.rs`, "Clear NIU transaction ID
    // counters"). Not cleared here: ttsim refuses a single ID's clear word
    // (`noc_clear_outstanding_req_cnt=0x80`) and this boot path is exercised
    // there.
    put(mb, IMAGES_READY, IMAGES_READY_MAGIC);
    publish();
}

// --- the command ring --------------------------------------------------------

/// Whether this tile's descriptor names a ring: zero [`RING_BASE`] is a module
/// whose launches are one slot or are staged by the host on every tile.
pub fn ring_active(mb: Mailbox) -> bool {
    get(mb, RING_BASE) != 0
}

/// Whether this tile was started by another tile's fan-out rather than by the
/// host: its descriptor names the dispatcher it reports to.
pub fn is_worker(mb: Mailbox) -> bool {
    get(mb, DISPATCHER) != 0
}

/// The L1 address of `slot`'s reader argument array, after its header.
fn slot_at(mb: Mailbox, slot: u32) -> u32 {
    slot_header_at(mb, slot).wrapping_add(SLOT_HEADER_BYTES)
}

use crate::wire::RING_HEADER_BYTES as SLOT_HEADER_BYTES;

/// The header of a slot: the tag names the module, so it is read before the
/// module's argument width is known and cannot follow the arrays.
fn slot_header_at(mb: Mailbox, slot: u32) -> u32 {
    get(mb, RING_BASE).wrapping_add(slot.wrapping_mul(get(mb, RING_STRIDE)))
}

/// Bytes of one slot's launch record: the header, the two argument arrays,
/// padding, then the generation word as the last word. The width is the
/// ring's widest (`wire::ring_record_bytes_max`), identical for every module
/// (tt-metal's `launch_msg_t` is a compile-time struct), so the generation
/// word sits at a fixed offset B can find before it trusts any slot word —
/// no descriptor word is consulted for the size.
fn slot_record_bytes(_mb: Mailbox) -> u32 {
    crate::wire::ring_record_bytes_max()
}

/// The generation word of `slot`: the record's last word. The host writes it
/// in the same store as the arrays, so its arrival publishes them.
fn slot_generation_at(mb: Mailbox, slot: u32) -> u32 {
    slot_header_at(mb, slot) + slot_record_bytes(mb) - 4
}

/// The done word of `slot`, the last word.
fn slot_done_at(mb: Mailbox, slot: u32) -> u32 {
    slot_header_at(mb, slot) + get(mb, RING_STRIDE) - 4
}

/// The generation a slot's launch was given, zero when the slot has never been
/// filled.
fn slot_generation(mb: Mailbox, slot: u32) -> u32 {
    // SAFETY: a slot word inside this tile's kernel config block; the host
    // writes it last, after the slot's argument arrays.
    unsafe { l1_read32(u64::from(slot_generation_at(mb, slot))) }
}

/// Read `slot`'s module tag (the two free words before its generation word) and
/// make it this tile's request: the dispatcher compares it with the record it
/// last loaded and moves the programs only when they differ. Returns false
/// (and puts nothing) when the tag never validates — a phantom slot from
/// stale L1 before the first install publishes the ring.
pub fn slot_tag(mb: Mailbox, slot: u32) -> bool {
    if slot == RING_NONE {
        return false;
    }
    let at = slot_header_at(mb, slot);
    // Seqlock on the generation word: the host publishes it last, but a
    // torn tag read (the slot being rewritten for a later lap while this
    // generation's header is still landing) must not be trusted — re-read
    // until the generation is stable across the tag read. Measured:
    // parallel-launch dispatcher alignment refusals from a torn tag
    // (src%64=35, 2026-12-15).
    let mut hi = 0;
    let mut lo = 0;
    let mut gen = 0;
    for _ in 0..65536 {
        let before = slot_generation(mb, slot);
        // SAFETY: the record's two tag words, inside this tile's kernel config block.
        hi = unsafe { l1_read32(u64::from(at)) };
        lo = unsafe { l1_read32(u64::from(at) + 4) };
        // A torn tag read (bulk record still landing) shows as a generation
        // change across the read or an unaligned offset — neither is a real
        // tag (record offsets are 64-aligned by construction).
        gen = slot_generation(mb, slot);
        if gen == before && before != 0 && lo % 16 == 0 {
            break;
        }
    }
    if lo % 16 != 0 || gen == 0 {
        // Stable garbage at this address: not a tear (that settles), a wrong
        // slot/base read — before the first install publishes the ring, B's
        // idle scan can consume a phantom slot from stale L1 image words.
        // Report invalid instead of feeding it to `dram_read`: the caller
        // stays in its idle loop (the read pointer already advanced past
        // this slot), and the real slot is picked up when the host fills it.
        put(mb, READ_AT, lo);
        put(mb, READ_TO, hi);
        put(mb, READ_LEN, slot);
        put(mb, READ_DONE, get(mb, RING_RPTR));
        unsafe { l1_write32(mb.result(), at) };
        publish();
        return false;
    }
    put(mb, MODULE_ID, 1);
    put(mb, RECORD_HI, hi);
    put(mb, RECORD_LO, lo);
    publish();
    true
}

/// The next queued slot, if any: the slot at B's own read pointer, once its
/// generation word (the record's last word) is newer than the generation B last
/// ran. The ring is consumed in the order the host filled it, so a slot whose
/// store is still in flight (its last word not yet visible) is waited for and
/// never skipped; a scan for the smallest visible generation could take a later
/// slot and then treat the earlier ones as already run.
///
/// tt-metal's consumer advances `launch_msg_rd_ptr` the same way
/// (`tt_metal/hw/firmware/src/tt-1xx/brisc.cc:536-545,572-573`).
pub fn ring_next(mb: Mailbox, generation: u32) -> Option<(u32, u32)> {
    // A ring install stages a zero RING_BASE (ring off), rewrites the
    // descriptor and slots, then publishes the base last. B's idle scan must
    // not consume across that window: re-read the base after the candidate
    // and abandon the scan if it moved (including to zero) — the next idle
    // pass retries against the fully landed ring.
    let base_before = get(mb, RING_BASE);
    if base_before == 0 {
        return None;
    }
    let depth = get(mb, RING_DEPTH);
    if depth == 0 {
        return None;
    }
    // The slot's generation word is the record's last word, written in the same
    // store as the kernel address, the grid and the arguments. Seeing a new
    // generation is therefore seeing a filled slot; there is no write pointer
    // to poll and none crosses PCIe.
    let rptr = get(mb, RING_RPTR);
    let slot = rptr % depth;
    let candidate = slot_generation(mb, slot);
    if candidate == 0 || candidate <= generation || get(mb, RING_BASE) != base_before {
        return None;
    }
    put(mb, RING_RPTR, rptr.wrapping_add(1));
    publish();
    Some((slot, candidate))
}

/// Point this tile's roles at `slot`: B and the three Tensors threads run on
/// the reader's array, NC on the writer's. The arrays are per generation, so
/// their addresses are not the ones the host staged at install.
pub fn point_roles(mb: Mailbox, slot: u32) {
    if slot == RING_NONE {
        return;
    }
    let reader = slot_at(mb, slot);
    let writer = reader + get(mb, RING_WRITER_OFFSET);
    // SAFETY: the arguments word of each of this tile's launch mailboxes, and
    // the ring slot it is made to name: both inside this tile's L1.
    unsafe {
        l1_write32(mb.args(), reader);
        l1_write32(Mailbox::nc().args(), writer);
        for thread in 0..3 {
            l1_write32(Mailbox::of(thread).args(), reader);
        }
    }
    publish();
}

/// The pre-role phase B last entered, for the host's stall dump
/// (`tt_isa::arch::blackhole::dm::PHASE`). One write per generation; the host
/// reads the word only when a launch stalls, so the phase names the step B was
/// in before it released any role. The card wedge that took the launch path
/// down could not be located without it, so it is not a redundant store.
pub fn phase(n: u32) {
    // SAFETY: the mover mailbox's phase word, inside this tile's L1. B owns it;
    // no image reads it.
    unsafe { l1_write32(tt_isa::arch::blackhole::dm::Mover::B.at(tt_isa::arch::blackhole::dm::PHASE), n) };
}

/// Record that `slot`'s generation has finished: the host polls this word
/// instead of the mailbox's `ACK`, which the next generation overwrites.
pub fn write_done(mb: Mailbox, slot: u32, generation: u32) {
    if slot == RING_NONE {
        return;
    }
    // SAFETY: the slot's done word, in this tile's kernel config block.
    unsafe { l1_write32(u64::from(slot_done_at(mb, slot)), generation) };
    publish();
}

/// Largest DRAM read one NoC request carries (`tt_isa::...::MAX_REQUEST_BYTES`).
const MAX_DRAM_REQUEST_BYTES: u32 = 16_384;

/// The coordinate a record endpoint's high word names: `x | y << 6`, which is
/// `Endpoint::hi`, not the `x | y << 8` packing the descriptor's [`SELF`] uses.
fn record_endpoint(hi: u32) -> (u8, u8) {
    ((hi as u8) & 0x3F, ((hi >> 6) as u8) & 0x3F)
}

/// Read `len` bytes of channel `hi` at `at` into this tile's L1 at `to_local`,
/// in one NoC request per 16 KiB, and wait for them.
///
/// The request is a plain NoC read of the bank's endpoint, exactly what
/// `Command::ReadDram` encodes (`tt_isa::arch::blackhole::noc`), because the
/// endpoint comes from the open chip's DRAM table and `DramRange` would name
/// `Dram::FULL`'s. tt-metal's prefetch core reads a relayed program the same
/// way: the program's bank endpoint plus its offset, not a host table lookup
/// (`cq_prefetch.cpp`, `process_relay_program_cmd`).
fn dram_read(mb: Mailbox, hi: u32, at: u32, to_local: u32, len: u32, site: u32) {
    let (x, y) = record_endpoint(hi);
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_DRAM_REQUEST_BYTES);
        let from = Endpoint { x, y, addr: at.wrapping_add(done) };
        if let Err(kind) = noc::issue(Niu::Noc0, &Command::Read { from, to_local: to_local.wrapping_add(done), len: n }, crate::noc::me(Niu::Noc0), TXN) {
            // `check_copy` refused it (congruence, length or an address past
            // MMIO). Leave the four numbers and the refusal kind for the
            // host's panic dump before stopping: the values are the whole
            // diagnosis, and the firmware cannot print. (Recording them
            // before every issue instead wedged the dispatcher itself —
            // measured 2026-12-15; the refusal path only.)
            use tt_isa::arch::blackhole::noc::niu::RequestError;
            put(mb, READ_AT, from.addr);
            put(mb, READ_TO, to_local.wrapping_add(done));
            put(mb, READ_LEN, n);
            put(mb, READ_DONE, done);
            let kind_code = match kind {
                RequestError::Alignment => 1,
                RequestError::Length => 2,
                RequestError::InlineToL1 => 3,
            };
            put(mb, READ_KIND, kind_code);
            // The refused read's own numbers ride in the panic code and the
            // result word — the two mailbox words the host verifiably reads:
            // the dump-block record above has never been observed to land
            // (every card wedge dumped zeros there).
            // code: base | kind<<8 | (src%16)<<12 | (dst%16)<<16 | (len%16)<<20
            //     | (src%64)<<24 | site<<30   (site: 0 header, 1 body, 2 iface, 3 map)
            // result: src (channel offset) — dst/len/done are in the code's
            // residues plus the dump record when it lands.
            unsafe { l1_write32(mb.result(), from.addr) };
            publish();
            fail_in(mb, code::READ | (kind_code << 8) | ((from.addr & 0xf) << 12) | (((to_local.wrapping_add(done)) & 0xf) << 16) | ((n & 0xf) << 20) | (((from.addr & 0x3f)) << 24) | ((site & 0x3) << 30));
        }
        done += n;
    }
    drain();
    // The words are in L1, written by the NoC past this core's L0 data cache,
    // and the poll above is a load that may be reordered past the loads that
    // read the destination. A fence before the first of those loads is what the
    // mover's own chunk read does after its `noc::wait` (`crate::mover`, "The
    // chunk is in L1, written by the NoC past the L0 cache"), and it is what
    // makes the header word `load_module` reads next the word this read wrote.
    // tt-metal's prefetcher never reads relayed bytes back with its own load
    // path (it forwards them with `noc_async_write`, `cq_prefetch.cpp`), and
    // metalium restores programs with a mover `READ` its B never loads
    // (`Session::restore_programs`); this is the fence that lets the dispatcher
    // do the move itself.
    publish();
}

/// Move this module's programs from its DRAM record into this tile's L1 when
/// the record id differs from the one this tile last loaded.
///
/// This is tt-metal's relayed-program shape: the program is a DRAM object, the
/// dispatch core reads it and writes each worker's binary, and the host never
/// writes a program word (`CQ_PREFETCH_CMD_RELAY_PROGRAM`,
/// `tt_metal/impl/dispatch/kernels/cq_commands.hpp:18-39`; `process_program_cmd`
/// in `cq_dispatch.cpp:519-610`). Every tile runs this for itself, so a module
/// switch costs one DRAM read per tile and no host staging at all.
///
/// The header is read over the program area and parsed before any program is
/// read: the reader's slot is the program area's own address, so the first
/// program read overwrites the header. Every field is copied to the stack
/// first.
pub fn load_module(mb: Mailbox) {
    let requested = get(mb, MODULE_ID);
    let hi = get(mb, RECORD_HI);
    let lo = get(mb, RECORD_LO);
    if requested == 0 || (get(mb, RESIDENT_HI) == hi && get(mb, RESIDENT_LO) == lo) {
        return;
    }
    // The record's header is read over the program staging base, not the
    // device-wide ring at `KERNEL_CONFIG.base`: the ring belongs to the queue.
    let program_base = get(mb, PROGRAM_BASE);
    dram_read(mb, hi, lo, program_base, RECORD_HEADER_WORDS * 4, 0);
    let header = |k: u32| unsafe { l1_read32(u64::from(program_base) + 4 * u64::from(k)) };
    if header(H_MAGIC) != RECORD_MAGIC {
        fail_in(mb, code::HEADER_MAGIC);
    }
    if header(H_VERSION) != RECORD_VERSION {
        fail_in(mb, code::HEADER_VERSION);
    }
    if header(H_RECORD_BYTES) > 0x40_0000 {
        fail_in(mb, code::HEADER_BYTES);
    }
    let enables = header(H_ENABLES);
    let flags = header(H_FLAGS);
    let mut offset = [0u32; 6];
    let mut words = [0u32; 6];
    let mut slot = [0u32; 6];
    for i in 0..6 {
        offset[i as usize] = header(H_PROG_OFFSET + i);
        words[i as usize] = header(H_PROG_WORDS + i);
        let relative = header(H_PROG_L1 + i);
        // The record's program offsets must be the one-read layout: the host
        // writes `RECORD_BODY_START + L1 offset`, and a record that does not
        // match would land one program over another.
        if offset[i as usize] != RECORD_BODY_START.wrapping_add(relative) {
            fail_in(mb, code::PROGRAM_OFFSET);
        }
        slot[i as usize] = program_base.checked_add(relative).unwrap_or_else(|| fail_in(mb, code::PROGRAM_OVERFLOW));
        if words[i as usize] != 0 {
            if words[i as usize] > mailbox::MAX_WORDS {
                fail_in(mb, code::PROGRAM_WORDS);
            }
            if !tt_isa::arch::blackhole::l1::program_fits(u64::from(slot[i as usize]), 4 * u64::from(words[i as usize])) {
                fail_in(mb, code::PROGRAM_FITS);
            }
        }
    }
    let ring_writer = header(H_RING_WRITER);
    let args_words = header(H_ARGS_WORDS);
    let iface_addr = header(H_IFACE_ADDR);
    let iface_words = header(H_IFACE_WORDS);
    let setup_l1 = program_base.checked_add(header(H_SETUP_L1)).unwrap_or_else(|| fail_in(mb, code::SETUP_OVERFLOW));
    let setup_words = header(H_SETUP_WORDS);
    let iface_offset = header(H_IFACE_OFFSET);
    // Parsed before the programs overwrite the header in L1.
    let coords = header(H_COORDS);
    let map_offset = header(H_MAP_OFFSET);
    let map_words = header(H_MAP_WORDS);
    if iface_words > IFACE_CAPACITY {
        fail_in(mb, code::IFACE_WORDS);
    }
    if iface_words != 0 && !tt_isa::arch::blackhole::l1::program_fits(u64::from(iface_addr), 4 * u64::from(iface_words)) {
        fail_in(mb, code::IFACE_FITS);
    }
    // The programs: the record's program area is the L1 program area, so one
    // read at the staging base places every program where its launch message
    // names it (`src/program_cache.rs`, `BODY_START`). The header was parsed
    // before this overwrites it in L1.
    let body_bytes = header(H_BODY_BYTES);
    if body_bytes == 0 || body_bytes > 0x40_0000 || !tt_isa::arch::blackhole::l1::program_fits(u64::from(program_base), u64::from(body_bytes)) {
        fail_in(mb, code::PROGRAM_FITS);
    }
    dram_read(mb, hi, lo.wrapping_add(RECORD_BODY_START), program_base, body_bytes, 1);
    // The pristine CB interface table, which every launch installs from.
    if iface_words != 0 {
        dram_read(mb, hi, lo.wrapping_add(iface_offset), iface_addr, 4 * iface_words, 2);
    }
    // The device's logical-to-physical map, from which the dispatcher derives
    // the worker set of every launch.
    if map_words != 0 && coords == 0 {
        fail_in(mb, code::MAP_FITS);
    }
    if map_words != 0 {
        dram_read(mb, hi, lo.wrapping_add(map_offset), coords, 4 * map_words, 3);
    }
    // The descriptor's per-module constants. The ring's base/depth/stride are
    // the device-wide install's and are not touched; only the writer offset
    // (which follows this module's argument width) moves with the module.
    put(mb, ARGS_WORDS, args_words);
    put(mb, WRITER_OFFSET, ring_writer);
    put(mb, RING_WRITER_OFFSET, ring_writer);
    put(mb, IFACE_WORDS, iface_words);
    put(mb, IFACE_ADDR, iface_addr);
    put(mb, SETUP_ADDR, setup_l1);
    put(mb, SETUP_WORDS, setup_words);
    // The number of argument blocks moves with the module (a writer or none),
    // and `patch_args_tile`/`fan_out` read it per launch. The module switch
    // arrives in the ring slot's tag, so this core repoints its own descriptor
    // here, from the record it just read, instead of the host restaging it.
    put(mb, BLOCKS, if flags & FLAG_WRITER != 0 { 2 } else { 1 });
    put(mb, COORDS, coords);
    // The launch messages name the programs that are now in L1. The host
    // staged the same addresses for its full install; on a module switch they
    // are the only words that change.
    // SAFETY: fixed launch-message words of this tile's five cores, inside L1.
    unsafe {
        let reader = (flags & FLAG_READER != 0).then_some((slot[0], words[0]));
        let (text, count) = reader.unwrap_or((0, 0));
        l1_write32(mb.program_addr(), text);
        l1_write32(mb.program_len(), count);
        let writer = (flags & FLAG_WRITER != 0).then_some((slot[1], words[1]));
        let (text, count) = writer.unwrap_or((0, 0));
        l1_write32(Mailbox::nc().program_addr(), text);
        l1_write32(Mailbox::nc().program_len(), count);
        for thread in 0..3 {
            let role = Mailbox::of(thread);
            l1_write32(role.program_addr(), slot[3 + thread as usize]);
            l1_write32(role.program_len(), words[3 + thread as usize]);
        }
        l1_write32(mb.enables(), enables);
    }
    put(mb, RESIDENT_HI, hi);
    put(mb, RESIDENT_LO, lo);
    publish();
}

/// Install this tile's live CB interface from the pristine copy the host staged
/// at the address the descriptor names, so a launch does not carry the table.
/// tt-metal's BRISC does the same from the launch message before it releases the
/// TRISCs (`setup_local_cb_read_write_interfaces`); the values are the host's
/// (`riscv::cb::interface`) and are identical for every tile.
pub fn install_iface(mb: Mailbox) {
    let words = get(mb, IFACE_WORDS);
    if words == 0 {
        return;
    }
    let pristine = get(mb, IFACE_ADDR);
    if words > IFACE_CAPACITY || pristine == 0 {
        fail_in(mb, code::INSTALL_IFACE);
    }
    // The launch head's interface word is the address the compiler gave the
    // CB interface (`args_for` in `src/runtime.rs`).
    // SAFETY: the arguments word of this tile's mailbox, and the interface
    // word of the block it names.
    let base = unsafe { l1_read32(mb.args()) };
    let interface = unsafe { l1_read32(u64::from(base) + 4 * u64::from(ARG_IFACE as u32)) };
    for k in 0..words {
        // SAFETY: the pristine table is the region the allocator reserved after
        // the live one (`src/alloc.rs`, `plan_cbs`), and the live table is the
        // interface the compiler emitted; both are inside this tile's L1.
        let value = unsafe { l1_read32(u64::from(pristine) + 4 * u64::from(k)) };
        unsafe { l1_write32(u64::from(interface) + 4 * u64::from(k), value) };
    }
    publish();
}

/// Run the module's semaphore setup on T0 and wait for it, the way BRISC
/// initialises the semaphores before it releases the TRISCs.
///
/// T0's launch message is borrowed for the run: its program address and length
/// are saved and put back, so the role launch that follows is the host's, and
/// its arguments are already the same base. Only B calls this, before it starts
/// any subordinate.
pub fn run_setup(mb: Mailbox, generation: u32) {
    let program = get(mb, SETUP_ADDR);
    let words = get(mb, SETUP_WORDS);
    if words == 0 {
        return;
    }
    let t0 = Mailbox::of(0);
    // SAFETY: T0's launch message, in the same L1, written by the host before
    // this run's generation.
    let (role_program, role_words, args) = unsafe { (l1_read32(t0.program_addr()), l1_read32(t0.program_len()), l1_read32(mb.args())) };
    let run = generation | SETUP_GENERATION;
    // SAFETY: as above; the role program is put back before the generation that
    // would run it is written.
    unsafe {
        l1_write32(t0.program_addr(), program);
        l1_write32(t0.program_len(), words);
        l1_write32(t0.args(), args);
        l1_write32(t0.generation(), run);
    }
    publish();
    loop {
        publish();
        // SAFETY: as above.
        let ack = unsafe { l1_read32(t0.ack()) };
        if ack == run {
            break;
        }
        // SAFETY: as above.
        if unsafe { l1_read32(t0.status()) } == status::PANICKED {
            fail_in(mb, code::SETUP_PANIC);
        }
    }
    // SAFETY: as above.
    unsafe {
        l1_write32(t0.program_addr(), role_program);
        l1_write32(t0.program_len(), role_words);
    }
    publish();
}

/// Fan this launch out to the workers: their two argument blocks, with each
/// worker's own coordinate word patched in, then its generation.
///
/// Returns how many workers were started, which is what [`join_workers`] waits
/// for. Each rectangle sends its argument payload as a linked multicast and
/// its generation as the unlinked terminator on the same rectangle and VC, so
/// no worker can read a half-written block: the generation is the word that
/// lets a worker read its arguments. The source-read fence follows all
/// rectangles. `slot` is the ring slot the blocks belong to, which each
/// worker's B needs to point its own roles at the same arrays; [`RING_NONE`]
/// when the module has no ring.
/// Columns in the coordinate map (`crate::mir::COORD_COLUMNS`).
const MAP_COLUMNS: u32 = 16;
/// The largest grid on Blackhole is 12x10; one slot of headroom.
const MAX_TILES: usize = 121;

/// The grid's destination runs for one launch.
///
/// One run is a maximal span of contiguous physical x in one physical row,
/// encoded as tt-metal's `NOC_MULTICAST_COORD` word (far corner low, near
/// corner high). A one-tile run is a unicast; a longer one is one multicast --
/// the same split the host's `worker_rectangles` made, and the form tt-metal's
/// dispatch uses for a kernel group's core ranges
/// (`ProgramBinaryCommandGenerator`, `tt_metal/impl/program/dispatch.cpp:1735`).
/// Derived once per launch and reused by every fan-out pass: the sort is the
/// expensive part and the map does not move between passes.
struct Runs {
    rect: [u32; MAX_TILES],
    count: usize,
    /// The root's packed NoC coordinate (`x | y << 6`), the multicast source:
    /// a rectangle that contains it delivers to one tile fewer than its area.
    source: u32,
}

impl Runs {
    fn tiles(&self, index: usize) -> u32 {
        let rect = self.rect[index];
        // Far corner in the low bits, near corner in the high bits.
        let x_far = rect & 0x3F;
        let y_far = (rect >> 6) & 0x3F;
        let x_near = (rect >> 12) & 0x3F;
        let y_near = (rect >> 18) & 0x3F;
        if x_far < x_near || y_far < y_near {
            return 0;
        }
        let area = (x_far - x_near + 1) * (y_far - y_near + 1);
        let sx = self.source & 0x3F;
        let sy = (self.source >> 6) & 0x3F;
        let inside = sx >= x_near && sx <= x_far && sy >= y_near && sy <= y_far;
        area - u32::from(inside)
    }
}

/// Derive the launch's runs from the module's coordinate map. A harvested chip
/// can leave holes in the physical column list (the twelve active columns are
/// two contiguous runs, `1..7` and `10..14`), so a physical row splits into
/// more than one contiguous x span. The fast path recognises a row-major map:
/// every logical row is one physical row with the same ascending list of
/// physical x coordinates. It splits that list into spans and merges
/// consecutive physical rows per span, giving one multicast a rectangle (two
/// for the twelve-column chip) without sorting the grid's 120 coordinates.
/// Any other map permutation falls back to sorting the packed coordinates
/// (`x | y << 6`) and merging equal x spans over consecutive physical rows.
/// Rectangles include the source; [`Runs::tiles`] subtracts it, and a
/// multicast excludes it without `NOC_CMD_BRCST_SRC_INCLUDE`.
fn grid_runs(mb: Mailbox, grid_x: u32, grid_y: u32) -> Runs {
    let mut runs = Runs { rect: [0; MAX_TILES], count: 0, source: 0 };
    let map = get(mb, COORDS);
    if map == 0 || grid_x == 0 || grid_y == 0 {
        fail_in(mb, code::MAP_PASS);
    }
    let count = grid_x.wrapping_mul(grid_y);
    if count > MAX_TILES as u32 {
        fail_in(mb, code::MAP_PASS);
    }
    // SAFETY: one word of the map this module loaded into its own L1.
    let at = |x: u32, y: u32| unsafe { l1_read32(u64::from(map) + 4 * u64::from(y * MAP_COLUMNS + x)) };
    let source = at(0, 0);
    if source == 0 {
        fail_in(mb, code::MAP_TILE);
    }
    runs.source = source;
    // Fast path: a row-major logical map with one physical row per logical
    // row and the same ascending physical x list on every row.
    let mut xs = [0u32; 16];
    let mut row_y = [0u32; 10];
    let mut ok = grid_x <= 16 && grid_y <= 10;
    if ok {
        let py0 = (source >> 6) & 0x3F;
        xs[0] = source & 0x3F;
        let mut x = 1u32;
        while ok && x < grid_x {
            let p = at(x, 0);
            if p == 0 {
                fail_in(mb, code::MAP_TILE);
            }
            if ((p >> 6) & 0x3F) != py0 {
                ok = false;
            }
            let px = p & 0x3F;
            if x > 0 && px <= xs[(x - 1) as usize] {
                ok = false;
            }
            xs[x as usize] = px;
            x += 1;
        }
        if ok {
            // Insertion sort the first row's x values into ascending order;
            // real maps are already ordered, but this keeps any row ordering
            // independent of how the columns were translated.
            for i in 1..grid_x as usize {
                let value = xs[i];
                let mut j = i;
                while j > 0 && xs[j - 1] > value {
                    xs[j] = xs[j - 1];
                    j -= 1;
                }
                xs[j] = value;
            }
            for i in 1..grid_x as usize {
                if xs[i] == xs[i - 1] {
                    ok = false;
                }
            }
        }
        let mut y = 0u32;
        while ok && y < grid_y {
            let p0 = at(0, y);
            if p0 == 0 {
                fail_in(mb, code::MAP_TILE);
            }
            let py = (p0 >> 6) & 0x3F;
            row_y[y as usize] = py;
            let mut x = 0u32;
            while ok && x < grid_x {
                let p = at(x, y);
                if p == 0 {
                    fail_in(mb, code::MAP_TILE);
                }
                if ((p >> 6) & 0x3F) != py || (p & 0x3F) != xs[x as usize] {
                    ok = false;
                }
                x += 1;
            }
            y += 1;
        }
    }
    if ok {
        // Contiguous x spans in the sorted x list.
        let mut spans = [(0u32, 0u32); 8];
        let mut nspans = 0usize;
        let mut i = 0usize;
        while i < grid_x as usize && ok {
            let x0 = xs[i];
            let mut x1 = x0;
            while i + 1 < grid_x as usize && xs[i + 1] == x1 + 1 {
                i += 1;
                x1 = xs[i];
            }
            if nspans == spans.len() {
                ok = false;
            } else {
                spans[nspans] = (x0, x1);
                nspans += 1;
            }
            i += 1;
        }
        if ok {
            // Physical rows in ascending order: insertion sort (at most ten).
            let n = grid_y as usize;
            for i in 1..n {
                let value = row_y[i];
                let mut j = i;
                while j > 0 && row_y[j - 1] > value {
                    row_y[j] = row_y[j - 1];
                    j -= 1;
                }
                row_y[j] = value;
            }
            for i in 1..n {
                if row_y[i] == row_y[i - 1] {
                    ok = false;
                }
            }
            if ok {
                // One rectangle per span per run of consecutive physical rows.
                let mut i = 0usize;
                while i < n {
                    let y0 = row_y[i];
                    let mut y1 = y0;
                    let mut j = i + 1;
                    while j < n && row_y[j] == y1 + 1 {
                        y1 = row_y[j];
                        j += 1;
                    }
                    for span in &spans[..nspans] {
                        let (x0, x1) = *span;
                        // tt-metal's NOC_MULTICAST_COORD: far corner low,
                        // near corner high.
                        runs.rect[runs.count] = (x1 | (y1 << 6)) | ((x0 | (y0 << 6)) << 12);
                        runs.count += 1;
                    }
                    i = j;
                }
                return runs;
            }
        }
    }
    // Fallback: arbitrary map permutation; sort all coordinates by the packed
    // `x | y << 6`, merge adjacent x in each physical row, then merge equal
    // spans across consecutive physical rows.
    let mut tiles = [0u32; MAX_TILES];
    let mut n = 0usize;
    let mut y = 0u32;
    while y < grid_y {
        let mut x = 0u32;
        while x < grid_x {
            let packed = at(x, y);
            if packed == 0 {
                fail_in(mb, code::MAP_TILE);
            }
            tiles[n] = packed;
            n += 1;
            x += 1;
        }
        y += 1;
    }
    for i in 1..n {
        let value = tiles[i];
        let mut j = i;
        while j > 0 && tiles[j - 1] > value {
            tiles[j] = tiles[j - 1];
            j -= 1;
        }
        tiles[j] = value;
    }
    let mut i = 0usize;
    while i < n {
        let (x0, y0) = (tiles[i] & 0x3F, (tiles[i] >> 6) & 0x3F);
        let mut j = i + 1;
        while j < n && (tiles[j] >> 6) & 0x3F == y0 && tiles[j] & 0x3F == (tiles[j - 1] & 0x3F) + 1 {
            j += 1;
        }
        let x1 = tiles[j - 1] & 0x3F;
        // One row's run, y0 == y1.
        runs.rect[runs.count] = x1 | (y0 << 6) | (x0 << 12) | (y0 << 18);
        runs.count += 1;
        i = j;
    }
    let row_runs = runs.count;
    let mut merged = [0u32; MAX_TILES];
    let mut used = [false; MAX_TILES];
    let mut count = 0usize;
    for i in 0..row_runs {
        if used[i] {
            continue;
        }
        let r = runs.rect[i];
        let (x0, x1) = ((r >> 12) & 0x3F, r & 0x3F);
        let y0 = (r >> 6) & 0x3F;
        let mut y1 = y0;
        used[i] = true;
        loop {
            let mut next = None;
            let mut j = i + 1;
            while j < row_runs {
                if !used[j] {
                    let rj = runs.rect[j];
                    if (rj >> 12) & 0x3F == x0 && rj & 0x3F == x1 && (rj >> 6) & 0x3F == y1 + 1 {
                        next = Some(j);
                        break;
                    }
                }
                j += 1;
            }
            match next {
                Some(j) => {
                    used[j] = true;
                    y1 += 1;
                }
                None => break,
            }
        }
        merged[count] = (x1 | (y1 << 6)) | ((x0 | (y0 << 6)) << 12);
        count += 1;
    }
    runs.rect[..count].copy_from_slice(&merged[..count]);
    runs.count = count;
    runs
}

/// Issue one rectangle's fan-out: the argument payload as a linked multicast,
/// then the generation as its unlinked terminator on the same rectangle and
/// VC. That is tt-metal's payload→flag pair in `SenderPipeImpl::send_rectangle_`
/// (`ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/mcast_pipe.inl:117-140`): the
/// linked request joins a VC sequence and the unlinked request ends it in
/// order at every receiver, so each worker sees its arguments before the
/// generation that releases it. The pair is per rectangle because a linked
/// transaction requires every request to name the same destination rectangle
/// (`NoC/MemoryMap.md`, `NOC_CMD_VC_LINKED`). No pass waits for per-recipient
/// write acknowledgements; [`drain_writes`] after the rectangles is the
/// source-read fence (`pipe_common.hpp:21-31`).
fn fan_rect(args: Option<(u32, u32, u32)>, generation: u32, rect: u32, me_hi: u32) {
    if let Some((src, dst, len)) = args {
        mcast(src, dst, len, rect, me_hi, true);
    }
    mcast(generation, generation, 4, rect, me_hi, false);
}

/// Every B patches this tile's packed NoC coordinate into its own argument
/// block(s): the word the mover reads as its transaction's local end. The
/// fan-out multicasts one args block to every worker, so the per-worker word is
/// patched here, in the worker's own L1, before any role is released.
pub fn patch_args_tile(mb: Mailbox) {
    let blocks = get(mb, BLOCKS);
    if blocks == 0 {
        return;
    }
    // SAFETY: the arguments pointer the host staged in this tile's mailbox.
    let args_at = unsafe { l1_read32(mb.args()) };
    if args_at == 0 {
        return;
    }
    let me = crate::noc::me(Niu::Noc0);
    let word = u32::from(me.0) | (u32::from(me.1) << 6);
    let tile_at = u64::from(args_at) + 4 * u64::from(ARG_TILE as u32);
    // SAFETY: the reader's block, the host staged it (or the multicast wrote
    // it) in this L1.
    unsafe { l1_write32(tile_at, word) };
    if blocks > 1 {
        let writer_offset = get(mb, WRITER_OFFSET);
        let writer_at = u64::from(args_at.wrapping_add(writer_offset)) + 4 * u64::from(ARG_TILE as u32);
        // SAFETY: as above, the writer's block.
        unsafe { l1_write32(writer_at, word) };
    }
    publish();
}

/// A worker's record tag rides in the argument head: copy it into this tile's
/// descriptor before [`load_module`] compares it with what is resident. The
/// block was multicast before the generation that woke this tile.
pub fn adopt_record_tag(mb: Mailbox) {
    // SAFETY: this tile's arguments pointer, staged at install and pointed at
    // the shared block by `point_roles`/the install.
    let base = unsafe { l1_read32(mb.args()) };
    // SAFETY: the two tag words of the block at `base`, inside this L1.
    let (hi, lo) =
        unsafe { (l1_read32(u64::from(base) + 4 * u64::from(ARG_RECORD_HI as u32)), l1_read32(u64::from(base) + 4 * u64::from(ARG_RECORD_LO as u32))) };
    put(mb, MODULE_ID, 1);
    put(mb, RECORD_HI, hi);
    put(mb, RECORD_LO, lo);
    publish();
}

/// Fan this launch out to the tiles of its grid: the argument blocks, then the
/// generation. The grid is in the launch record
/// (`{kernel address, grid, args}`); the worker tiles are derived on this core
/// from the module's coordinate map. Each rectangle sends its argument
/// multicast linked and its generation multicast as the unlinked terminator on
/// the same rectangle and VC, then the NIU source-read fence follows all
/// rectangles, so every worker sees its arguments before its generation
/// without waiting per-recipient write acks (tt-metal's `mcast_pipe.inl`
/// payload/flag ordering and `wait_write_sources_read`).
///
/// Returns how many workers were started, which is what [`join_workers`] waits
/// for, and the completion register's count at fan-out. A one-tile grid starts
/// nobody: this core is the kernel.
pub fn fan_out(mb: Mailbox, slot: u32) -> (u32, u32) {
    // Only the dispatcher starts the grid. A worker's descriptor names the same
    // device-wide ring and it can name the slot the fan-out gave it, so the
    // ring's presence is not the test; being somebody's worker is.
    if slot == RING_NONE || is_worker(mb) || !ring_active(mb) {
        return (0, completion_capture());
    }
    let record = slot_header_at(mb, slot);
    // SAFETY: the launch record's grid words, inside this tile's kernel
    // config block and published by the slot's generation.
    let (grid_x, grid_y) = unsafe { (l1_read32(u64::from(record) + 12), l1_read32(u64::from(record) + 16)) };
    if grid_x == 0 || grid_y == 0 {
        fail_in(mb, code::MAP_PASS);
    }
    let runs = grid_runs(mb, grid_x, grid_y);
    if runs.count == 0 {
        // A one-tile grid starts nobody, so every pass would be an empty drain.
        return (0, completion_capture());
    }
    let args_words = get(mb, ARGS_WORDS);
    let writer_offset = get(mb, WRITER_OFFSET);
    // The record is the header, both argument arrays and the generation (the
    // record's last word), rounded to the host's 32-byte stores; the slot
    // reserves one more 32-byte block for the done word (`device::slot_bytes`).
    // A width that does not fit the installed stride is a corrupt descriptor,
    // so the guard follows the ring instead of a compiled-in bound.
    let record = crate::wire::ring_record_bytes(writer_offset);
    if writer_offset == 0 || record + 32 > get(mb, RING_STRIDE) {
        fail_in(mb, code::FANOUT_ARGS);
    }
    // SAFETY: the arguments word of this tile's mailbox.
    let args_at = unsafe { l1_read32(mb.args()) };
    // Workers read the shared block at the address the host staged at install
    // (slot 0's reader array); the dispatcher reads its own slot. The block
    // carries the record tag in its head, so no separate tag pass is needed.
    let worker_at = slot_at(mb, 0);
    // The completion register's count at launch start: the workers' reports
    // add to it, so join_workers compares against this base. No worker of this
    // launch can have reported before the generation below is posted, and
    // every report of the previous launch landed before its join returned.
    let base = completion_capture();
    let args = if args_words != 0 {
        let blocks = get(mb, BLOCKS);
        // The two argument blocks are contiguous in the record: the writer's
        // array sits `writer_offset` bytes from the reader's (the argument
        // width rounded to 16) and `ring_record_bytes` reserves both arrays,
        // so one span carries both and ends before the generation word. The
        // bytes between the arrays are the slot's stale padding; no worker
        // reads them.
        if blocks > 2 {
            fail_in(mb, code::FANOUT_ARGS);
        }
        let len = if blocks == 2 { writer_offset + 4 * args_words } else { 4 * args_words };
        Some((args_at, worker_at, len))
    } else {
        None
    };
    // The generation each worker is to see is the one this launch put in this
    // tile's own mailbox; an L1 copy's two addresses must be congruent mod 16.
    let generation = Mailbox::b().generation() as u32;
    let me = crate::noc::me(Niu::Noc0);
    let me_hi = u32::from(me.0) | (u32::from(me.1) << 6);
    let mut issued = false;
    for index in 0..runs.count {
        if runs.tiles(index) == 0 {
            continue;
        }
        fan_rect(args, generation, runs.rect[index], me_hi);
        issued = true;
    }
    if issued {
        // tt-metal's source-read fence after the sends (`SenderPipeImpl::fence_`,
        // `mcast_pipe.inl:337-350`): the argument and generation L1 sources
        // have left the NIU before this tile can reuse them.
        drain_writes();
    }
    (grid_x.wrapping_mul(grid_y).wrapping_sub(1), base)
}

/// The NoC overlay stream register tt-metal uses as the worker completion
/// counter on Blackhole (`DISPATCH_MESSAGE_ADDR`,
/// `tt_metal/jit_build/jit_device_config.cpp:135`; stream 48 is the WORKER
/// dispatch core's, register 270 =
/// `STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE_REG_INDEX`,
/// `noc_overlay_parameters.h`), at the overlay's fixed base `0xFFB40000`.
/// A worker's report is a posted inline-DW write of `1 <<
/// REMOTE_DEST_BUF_WORDS_FREE_INC` (bit 6), which adds one to the register
/// (`notify_dispatch_core_done`, `tt_metal/hw/inc/internal/firmware_common.h:257`).
const COMPLETION_STREAM: u32 = 48;
const COMPLETION_WRITE_OFF: u64 = 270 * 4;
/// The same stream's readable space-available register (index 297, offset
/// `0x4A4`): the dispatcher polls this one (`wait_worker_completion`,
/// `tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:1078`). The register is
/// `MEM_WORD_ADDR_WIDTH` = 17 bits wide and wraps; the delta is masked to that
/// width, which is the exact count while a launch has fewer than 2^17 reports
/// (a grid has at most 120 tiles).
const COMPLETION_READ_OFF: u64 = 297 * 4;
const COMPLETION_MASK: u32 = 0x1_FFFF;
const COMPLETION_INC: u32 = 1 << 6;

/// The completion register's count now.
fn completion_count() -> u32 {
    let at = 0xFFB4_0000 + u64::from(COMPLETION_STREAM) * 0x1000 + COMPLETION_READ_OFF;
    // SAFETY: read-only MMIO register in this tile's overlay aperture.
    unsafe { read_volatile(at as *const u32) }
}

/// The count at fan-out: the base [`join_workers`] measures against, so the
/// register need never be reset and a launch's count is exact across wraps.
fn completion_capture() -> u32 {
    completion_count()
}

/// Wait until `target` workers have reported this launch complete. Workers
/// each post one inline write that increments the overlay stream register;
/// the dispatcher polls its own register (`wait_worker_completion`,
/// `tt_metal/impl/dispatch/kernels/cq_dispatch.cpp:1078`).
pub fn join_workers(target: u32, base: u32) {
    if target == 0 {
        return;
    }
    // The completion register is MMIO, not L1: `read_volatile` is the read
    // `wait_worker_completion` makes (`cq_dispatch.cpp:1078`) and needs no
    // fence, since no store precedes it and the branch consumes its result.
    loop {
        if completion_count().wrapping_sub(base) & COMPLETION_MASK >= target {
            break;
        }
    }
}

/// Tell the dispatcher this tile has finished. A no-op on the dispatcher
/// itself and on a launch the host started here directly, which is exactly what
/// a zero [`DISPATCHER`] field says.
///
/// This is tt-metal's `notify_dispatch_core_done`
/// (`tt_metal/hw/inc/internal/firmware_common.h:257`): a posted inline
/// double-word write (`NOC_CMD_WR_INLINE`, no response mark) to the
/// dispatcher's completion register with `1 << 6` as the data.
pub fn report(mb: Mailbox) {
    let dispatcher = get(mb, DISPATCHER);
    if dispatcher == 0 {
        return;
    }
    let (x, y) = endpoint(dispatcher);
    let me = crate::noc::me(Niu::Noc0);
    let me_hi = u32::from(me.0) | (u32::from(me.1) << 6);
    let targ_hi = u32::from(x) | (u32::from(y) << 6);
    let write_reg = 0xFFB4_0000 + u64::from(COMPLETION_STREAM) * 0x1000 + COMPLETION_WRITE_OFF;
    use niu::initiator::*;
    // SAFETY: initiator 0's registers on this tile's NIU; the command is not
    // touched while its `CMD_CTRL` low bit reads 1 (`MemoryMap.md`).
    unsafe {
        while read_volatile(nreg(CMD_CTRL)) & 1 != 0 {}
        write_volatile(nreg(TARG_ADDR_LO), write_reg as u32);
        write_volatile(nreg(TARG_ADDR_MID), 0);
        write_volatile(nreg(TARG_ADDR_HI), targ_hi);
        write_volatile(nreg(RET_ADDR_LO), 0);
        write_volatile(nreg(RET_ADDR_MID), 0);
        write_volatile(nreg(RET_ADDR_HI), me_hi);
        write_volatile(nreg(PACKET_TAG), 0);
        // `NOC_CMD_WR | NOC_CMD_WR_INLINE | NOC_CMD_VC_STATIC | STATIC_VC(1)`,
        // posted: no `RESP_MARKED`.
        write_volatile(nreg(CTRL), 2 | 8 | (1 << 7) | (1 << 13));
        write_volatile(nreg(AT_LEN_BE), 0xF);
        write_volatile(nreg(AT_DATA), COMPLETION_INC);
        write_volatile(nreg(CMD_CTRL), 1);
        let _ = read_volatile(nreg(CMD_CTRL));
    }
}
