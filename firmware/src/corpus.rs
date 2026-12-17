//! The body of the generic Tensix program runner, shared by the `corpus` (T1)
//! and `corpus_t0` (T0) images.
//!
//! Generic over the pushing core and its Tensix thread because which one is right
//! differs by target. ttsim models the RISC-V view of `Dst` only for T1
//! (divergence row 12). Silicon needs the program to run on thread 0, because
//! `UNPACR` in multi-context mode reads `ADCs[ContextADC]` -- thread 0 -- whichever
//! thread issues it, while the `SETADC*` instructions that program it write the
//! issuing thread's (divergence row 45). The core and thread stay type
//! parameters, so `PushesTo` still rules out the pairings that hang.

use crate::cfg::write_config_field;
use crate::tensix::PushesTo;
use crate::tensix::{load_mop_config, push_word, read_dst32, wait_for_coprocessor};
use crate::{fail, finish, l1_read32, l1_write32, publish, spin};
use tt_isa::arch::Arch;
use tt_isa::arch::blackhole::Blackhole;
use tt_isa::arch::blackhole::mailbox::guard::{self, Guard};
use tt_isa::arch::blackhole::mailbox::launch::{self, Mailbox};
use tt_isa::arch::blackhole::mailbox::{self, panic_code, status};
use tt_isa::arch::blackhole::sfpu::dst32_address;
use tt_isa::cfg::ConfigBank;
use tt_isa::tensix::TensixThread;

pub fn run<Riscv, Thread>() -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    run_in::<Riscv, Thread>(Mailbox::single_core())
}

/// The same runner, reporting through a role launch mailbox: one of three cores
/// each running its own part of a kernel (`tt_isa::arch::blackhole::mailbox::launch`).
pub fn run_role<Riscv, Thread>() -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    run_in::<Riscv, Thread>(Mailbox::of(Thread::INDEX))
}

/// Run a launch's program as RISC-V code, the way tt-metal's kernels run: the
/// launch message names the program (an L1 address in the program cache), its
/// word count and the arguments base; the core calls it with `a0` at the
/// arguments and publishes `RESULT` and `ACK`.
///
/// RISCV B is the dispatcher (`tt_isa::arch::blackhole::mailbox::launch::Mailbox::b`), as
/// tt-metal's BRISC is: on a generation it invalidates every instruction cache
/// with `icache_mask` (`ENABLE_ALL`), starts each subordinate the launch
/// enables by writing that generation to its mailbox, runs its own program,
/// then joins those cores before acknowledging. The host signals B alone and
/// waits for its single `ACK`.
///
/// Resident: after acknowledging one generation a core waits for the next, so
/// the host does not reload this image per launch (tt-metal's main loops). The
/// program is a leaf of RV32IM, ends in `ret`, and uses the caller-saved
/// registers only.
///
/// The next generation comes from either of two places: B's own mailbox, which
/// the host (or, on a worker, its parent's fan-out) writes, or the command ring
/// (`crate::dispatch`), which queues generations for a dispatcher tile while the
/// previous one runs. A ring generation is pointed at its slot's argument arrays
/// before the program is called, and the slot's done word is written after the
/// `ACK`.
pub fn run_exec(mb: Mailbox, icache_mask: u32) -> ! {
    let dispatch = mb == Mailbox::b();
    crate::disable_gathering();
    crate::configure_l1_data_cache();
    // The executor images are already here; every other tile's are not. The
    // host staged them once with this tile's plan, and the tiles it names hold
    // their cores until the acknowledgement count proves the copy landed
    // (`firmware/src/dispatch.rs`, `replicate_images`; tt-metal writes a
    // worker's binary from its dispatcher core, `cq_dispatch.cpp:857-960`).
    if dispatch {
        crate::dispatch::replicate_images(mb);
    }
    // B invalidates every cache at boot, before the host releases the cores
    // whose images it has just written (tt-metal: BRISC's mask store, then
    // `deassert_all_reset`). The host waits for `RUNNING` after this.
    if dispatch {
        // SAFETY: the documented invalidate register, written from the core
        // that owns the mask; the backend is out of reset before this image
        // runs.
        unsafe { crate::ttinsn::invalidate_icache(mb.status(), icache_mask) };
    }
    // SAFETY: fixed aligned mailbox words inside L1; the host wrote the launch
    // message before this core left reset.
    unsafe { l1_write32(mb.status(), status::RUNNING) };
    publish();
    let mut generation = unsafe { l1_read32(mb.generation()) };
    // The ring slot the current generation came from: [`RING_NONE`] on a
    // worker, which reads the shared argument block at slot 0's address.
    let mut slot = crate::dispatch::RING_NONE;
    loop {
        if generation != 0 {
            // The dispatch phases below are marked on the timestamper when the
            // host asked for a trace: the role START/RETIRED pair brackets only
            // the roles' own programs, and the fan-out, the interface install,
            // the setup and the join all run outside it. Without these marks a
            // launch's wall time is unattributable between those phases.
            let tracing = unsafe { l1_read32(mb.trace()) } != 0;
            let phase_mark = |event: u32| trace(tracing, DISPATCH_SRC, event);
            // A launch starts with both NIUs' transaction counters at zero, so a
            // run that ended on an unanswered acknowledgement (`noc::reset`) does
            // not wedge this tile for the next one.
            //
            // The download list's ID is drained first: `CLEAR_OUTSTANDING` under
            // a request that is still in flight underflows the 8-bit counter
            // (it wraps silently) and wedges that ID for good -- the class a
            // host list between generations exposed. A download
            // publishes `DONE` only after its own wait, and this covers the
            // error path and any ack that outlived it.
            if dispatch {
                crate::dispatch::phase(1);
                if let Some(txn) = tt_isa::arch::blackhole::noc::niu::TxnId::new(tt_isa::arch::blackhole::dm::TXN_DOWNLOAD) {
                    crate::noc::wait(txn);
                }
            }
            crate::noc::reset();
            // The programs are a DRAM object: when this launch names a module
            // this tile has not loaded, read it out of its record and write it
            // where the launch messages point (`firmware/src/dispatch.rs`,
            // tt-metal's relayed program, `cq_commands.hpp:18-39`). Before the
            // ring is read, because the record carries the ring's layout.
            if dispatch {
                crate::dispatch::phase(2);
                // A worker's record tag rides in the argument head; the
                // dispatcher's was set by `slot_tag` from the slot itself.
                if crate::dispatch::is_worker(mb) {
                    crate::dispatch::adopt_record_tag(mb);
                }
                crate::dispatch::load_module(mb);
            }
            // The ring queues generations; only this one runs. Point every role
            // at this generation's argument arrays before anything reads them.
            // A worker's block is the shared one at slot 0's address.
            if dispatch && crate::dispatch::ring_active(mb) {
                crate::dispatch::phase(3);
                if crate::dispatch::is_worker(mb) {
                    crate::dispatch::point_roles(mb, 0);
                } else {
                    crate::dispatch::point_roles(mb, slot);
                }
                // The fan-out hands each worker this tile's generation word, so
                // a generation the ring carried is made this tile's own: the
                // workers start on it exactly as they do one the host wrote.
                // SAFETY: this tile's own B mailbox, in its L1.
                unsafe { l1_write32(mb.generation(), generation) };
                publish();
            }
            // The fan-out multicasts one argument block to every worker, so
            // the block's per-worker word -- this tile's packed NoC coordinate,
            // which the mover reads as its transaction's local end -- is the
            // dispatcher's until each worker patches its own here, before any
            // role reads the block (`firmware/src/dispatch.rs`,
            // `patch_args_tile`).
            if crate::dispatch::is_worker(mb) {
                crate::dispatch::patch_args_tile(mb);
            }
            let enables = unsafe { l1_read32(mb.enables()) };
            let program = unsafe { l1_read32(mb.program_addr()) } as u64;
            let words = unsafe { l1_read32(mb.program_len()) };
            let args = unsafe { l1_read32(mb.args()) };
            // A bad address would execute whatever lies there, so the range is
            // checked here rather than trusted. The dispatcher may be enabled
            // with no program of its own (a launch with no reader on B).
            let runs_own = !dispatch || enables & launch::ENABLE_B != 0;
            if runs_own {
                let bytes = u64::from(words) * 4;
                if program == 0 || program % 16 != 0 || words == 0 || words > mailbox::MAX_WORDS || !tt_isa::arch::blackhole::l1::program_fits(program, bytes) {
                    fail_in(mb, mailbox::panic_code::EXPLICIT);
                }
            }
            let mut workers = 0u32;
            let mut completion_base = 0u32;
            // Every cache is invalidated before any core is told to run, so the
            // programs the host has just placed are fetched, not old ones
            // (tt-metal's `run_triscs` follows the same mask store, `brisc.cc:591`
            // then `:593`).
            if dispatch {
                // The mask store first: `fan_out` starts the workers, and a worker
                // started before the store fetches whatever its cache holds.
                // SAFETY: as above; the mask covers every core, so the program the
                // host placed is what each one fetches.
                unsafe { crate::ttinsn::invalidate_icache(mb.status(), icache_mask) };
                // Then the fan-out: the workers' launches run while this tile
                // installs its own interface and runs its own setup. Then the
                // interface (tt-metal's worker firmware installs it from its own
                // copy, so a launch does not carry it) and the semaphore setup,
                // both before any subordinate starts.
                crate::dispatch::phase(4);
                phase_mark(DISPATCH_PHASE_START);
                let (count, base) = crate::dispatch::fan_out(mb, slot);
                workers = count;
                completion_base = base;
                phase_mark(DISPATCH_PHASE_FANOUT);
                crate::dispatch::phase(5);
                crate::dispatch::install_iface(mb);
                crate::dispatch::phase(6);
                phase_mark(DISPATCH_PHASE_IFACE);
                crate::dispatch::run_setup(mb, generation);
                crate::dispatch::phase(7);
                phase_mark(DISPATCH_PHASE_SETUP);
                for (enable, subordinate) in SUBORDINATES {
                    if enables & enable != 0 {
                        // SAFETY: a fixed aligned mailbox word of another core
                        // in the same L1.
                        unsafe { l1_write32(subordinate.generation(), generation) };
                    }
                }
                publish();
            } else if icache_mask != 0 {
                // SAFETY: the range was checked above, and the host published
                // the words before writing this generation.
                unsafe { crate::ttinsn::invalidate_icache(program + 4 * (u64::from(words) - 1), icache_mask) };
            }
            if runs_own {
                if dispatch {
                    crate::dispatch::phase(8);
                }
                // Timestamper START/RETIRED around this core's own program,
                // the `run_once` pair on the executor path: the host's trace
                // dump reads this core's compute span off them. Gated on the
                // mailbox `trace` word the host stages (`SKAM_TRACE`).
                let tracing = unsafe { l1_read32(mb.trace()) } != 0;
                let src = if mb == Mailbox::b() {
                    mailbox::trace::MOVER
                } else if mb == Mailbox::nc() {
                    4
                } else {
                    // SAFETY: the host wrote this core's thread index.
                    unsafe { l1_read32(mb.thread_index()) }
                };
                trace(tracing, src, mailbox::trace::START);
                // SAFETY: the range was checked above, and the host published
                // the words before writing this generation.
                unsafe {
                    let ret = crate::ttinsn::call_with(program, args);
                    l1_write32(mb.result(), ret);
                }
                trace(tracing, src, mailbox::trace::RETIRED);
                publish();
            }
            if dispatch {
                crate::dispatch::phase(9);
                phase_mark(DISPATCH_PHASE_RELEASED);
                join(mb, generation, enables);
                // The workers this launch started over the NoC, each of which
                // reports one increment when its own join is done.
                crate::dispatch::phase(10);
                phase_mark(DISPATCH_PHASE_JOINED);
                crate::dispatch::join_workers(workers, completion_base);
                crate::dispatch::phase(11);
                phase_mark(DISPATCH_PHASE_WORKERS);
            }
            // Tell the dispatcher this tile is done, if one is waiting. Before
            // the ACK, not after: the next launch's fan-out captures the
            // completion register's count, and a report that lands after that
            // capture would be counted against the launch it does not belong
            // to.
            crate::dispatch::report(mb);
            // SAFETY: fixed aligned mailbox words inside L1. The ACK is the
            // role's completion handshake: `run_setup` waits for T0's, and the
            // dispatcher's `join` waits for every enabled role's. The
            // dispatcher's own ACK was read by the host-started path and the
            // stall dump, both gone, so this core skips it.
            unsafe {
                l1_write32(mb.status(), status::DONE);
                if !dispatch {
                    l1_write32(mb.ack(), generation);
                }
            }
            publish();
            // After the ACK, and only after it: the slot's done word tells the
            // host this generation finished, and the next launch may fill the
            // next slot the moment it appears. Only the dispatcher's word is
            // polled (`runtime::Pending::slot` names the dispatcher tile); a
            // worker is joined through its report, so its own copy is never
            // read.
            if dispatch && !crate::dispatch::is_worker(mb) && crate::dispatch::ring_active(mb) {
                crate::dispatch::write_done(mb, slot, generation);
                phase_mark(DISPATCH_PHASE_DONE);
                crate::dispatch::phase(12);
            }
        }
        loop {
            publish();
            // SAFETY: as above.
            let next = unsafe { l1_read32(mb.generation()) };
            if next != 0 && next != generation {
                generation = next;
                break;
            }
            // The ring: the next slot the host filled, if any. One generation
            // runs at a time; the ring only queues the ones behind it. Only the
            // dispatcher consumes it: the host fills the dispatcher's L1 copy,
            // and a worker's copy of a slot holds whatever the previous module
            // left there, which it would read as a filled slot. A worker is
            // woken by the fan-out's generation, never by the ring.
            if dispatch && !crate::dispatch::is_worker(mb) && crate::dispatch::ring_active(mb) {
                if let Some((next_slot, next_generation)) = crate::dispatch::ring_next(mb, generation) {
                    slot = next_slot;
                    generation = next_generation;
                    // The slot carries the module it belongs to; make it this
                    // tile's request before `load_module` runs at the top. A
                    // phantom slot (stale L1 read before the first install
                    // publishes the ring) is skipped: the read pointer already
                    // advanced past it, and the idle scan picks up the real
                    // slot when the host fills it.
                    if crate::dispatch::slot_tag(mb, slot) {
                        break;
                    }
                }
            }
            // Nothing is pending: a download list the host staged in the mover
            // mailbox runs on this resident B, so a post-launch D2H needs no
            // mover re-image (metalium's shape: a `HOST_WRITE` entry in the
            // list the resident B runs). A queued generation above wins.
            if dispatch {
                service_downloads();
            }
        }
        // SAFETY: as above.
        unsafe { l1_write32(mb.status(), status::RUNNING) };
        publish();
    }
}

/// The download list the host stages in the mover mailbox, run by the
/// executor's B between generations.
///
/// A launch replaces the mover's image on its tile, and re-booting that image
/// after a launch is the swap the board has not survived. So the resident
/// executor B services the same list the mover image would: `READ` a page into
/// L1, `WAIT` for the reads, `HOST_WRITE` the staged bytes to pinned host
/// memory. The protocol words are `dm::Mover::B`'s (`\`OP\` = \`op::LIST\``,
/// `LEN`, a fresh `SEQ`, `DONE` = that `SEQ` when the list has landed), which
/// the host already writes for the mover, so one host path drives both.
///
/// Only what a download needs is accepted: a plain `READ`, `WAIT`, and
/// `HOST_WRITE` (metalium's entry set, `tt-isa/src/dm.rs::op`). A GDDR write is
/// NC's and is refused here as the mover's direction table refuses it.
fn service_downloads() {
    use tt_isa::arch::blackhole::dm::{self, Descriptor, Entry, Transform, op};
    use tt_isa::arch::blackhole::noc::niu::{DramMove, HostMove, Niu, TxnId};

    let m = dm::Mover::B;
    let command = unsafe { l1_read32(m.at(dm::OP)) };
    let seq = unsafe { l1_read32(m.at(dm::SEQ)) };
    let done = unsafe { l1_read32(m.at(dm::DONE)) };
    if command != op::LIST || seq == 0 || seq == done {
        return;
    }
    let usable = unsafe { l1_read32(m.at(dm::USABLE)) };
    let count = unsafe { l1_read32(m.at(dm::LEN)) };
    let Some(txn) = TxnId::new(dm::TXN_DOWNLOAD) else {
        return;
    };
    let me = crate::noc::me(Niu::Noc0);
    // Reads complete on the NIU-wide response count, not the per-ID
    // outstanding counter the wait drains (`tt_isa::…::niu`), so the list's
    // reads are counted and drained explicitly before DONE: a read response
    // still in flight when the next generation's `noc::reset` clears this ID
    // would decrement a zero 8-bit counter and wedge it.
    let read_base = crate::noc::read_responses();
    let mut reads_issued = 0u32;
    let mut code = 0u32;
    if count > dm::LIST_MAX {
        code = dm::error::LENGTH;
    } else {
        'entries: for index in 0..u64::from(count) {
            let at = m.list + index * dm::ENTRY_BYTES;
            let mut words = [0u32; 8];
            for (k, word) in words.iter_mut().enumerate() {
                // SAFETY: a word of the mover's list buffer, inside L1.
                *word = unsafe { l1_read32(at + 4 * k as u64) };
            }
            match Entry::decode(usable, words) {
                Ok(Entry::Move { descriptor: descriptor @ Descriptor { op: op::READ, .. }, transform: Transform::None }) => {
                    // SAFETY: `Entry::decode` checked the range is inside the
                    // channel and the destination inside L1.
                    let Ok(mv) = DramMove::new(descriptor.range, descriptor.l1, false, me, txn, Niu::Noc0) else {
                        code = dm::error::ALIGNMENT;
                        break 'entries;
                    };
                    for r in mv.words() {
                        crate::noc::issue_dram_on::<false>(r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn);
                        reads_issued += 1;
                    }
                }
                Ok(Entry::Host { write: true, host_lo, host_hi, l1, len }) => {
                    let mv = HostMove { host_lo, host_hi, l1, len, write: true, me, txn };
                    for r in mv.words() {
                        crate::noc::issue_host(r, txn);
                    }
                }
                Ok(Entry::Wait) => {
                    crate::noc::wait(txn);
                    while crate::noc::read_responses().wrapping_sub(read_base) < reads_issued {
                        core::hint::spin_loop();
                    }
                    publish();
                }
                _ => {
                    code = dm::error::OP;
                    break 'entries;
                }
            }
        }
        if code == 0 {
            // The list's last host write has landed before DONE is published,
            // and every read's response has come back, on both counters.
            crate::noc::wait(txn);
            while crate::noc::read_responses().wrapping_sub(read_base) < reads_issued {
                core::hint::spin_loop();
            }
        }
    }
    // SAFETY: the mover's mailbox words, inside L1; the host polls DONE.
    unsafe { l1_write32(m.at(dm::ERROR), code) };
    publish();
    // SAFETY: as above; `DONE = SEQ` is the host's completion witness.
    unsafe { l1_write32(m.at(dm::DONE), seq) };
    publish();
}

/// The cores the dispatcher starts, with the [`mailbox::launch`] enable bit that
/// selects each (tt-metal's `subordinate_sync`: NC and the three Tensix
/// threads).
const SUBORDINATES: [(u32, Mailbox); 4] = [
    (launch::ENABLE_NC, Mailbox::nc()),
    (launch::ENABLE_T0, Mailbox::of(0)),
    (launch::ENABLE_T1, Mailbox::of(1)),
    (launch::ENABLE_T2, Mailbox::of(2)),
];

/// Wait for every enabled subordinate to acknowledge `generation`, the way
/// BRISC's `wait_ncrisc_trisc` does; a subordinate that panicked stops this
/// core too, so the host sees one panicked core rather than a timeout.
fn join(mb: Mailbox, generation: u32, enables: u32) {
    for (enable, subordinate) in SUBORDINATES {
        if enables & enable == 0 {
            continue;
        }
        loop {
            publish();
            // SAFETY: fixed aligned mailbox words inside L1.
            let ack = unsafe { l1_read32(subordinate.ack()) };
            if ack == generation {
                break;
            }
            // SAFETY: as above.
            if unsafe { l1_read32(subordinate.status()) } == status::PANICKED {
                fail_in(mb, mailbox::panic_code::EXPLICIT);
            }
        }
    }
}

/// Stop, having said why in `mb` as well as in the single-core mailbox the
/// panic path always uses.
pub(crate) fn fail_in(mb: Mailbox, code: u32) -> ! {
    // SAFETY: fixed aligned mailbox locations inside L1.
    unsafe {
        l1_write32(mb.panic_code(), code);
        l1_write32(mb.status(), status::PANICKED);
    }
    fail(code)
}

/// The dispatcher's own phase marks, on a source of their own so the role
/// spans (0..3) and the mover's list events (source 3) stay readable apart.
/// The role START/RETIRED pair brackets only each role's program; everything
/// between the host's generation and the role's first instruction -- the
/// download, the fan-out, the interface install, the setup -- and everything
/// after the last role retires -- the join and the done word -- is outside it.
const DISPATCH_SRC: u32 = 5;
const DISPATCH_PHASE_START: u32 = 1;
const DISPATCH_PHASE_FANOUT: u32 = 2;
const DISPATCH_PHASE_IFACE: u32 = 3;
const DISPATCH_PHASE_SETUP: u32 = 4;
const DISPATCH_PHASE_RELEASED: u32 = 5;
const DISPATCH_PHASE_JOINED: u32 = 6;
const DISPATCH_PHASE_WORKERS: u32 = 7;
const DISPATCH_PHASE_DONE: u32 = 8;

/// Record `event` through the tile's timestamper, if the host asked for it.
///
/// One store per event, of a 128-bit event, which the timestamper writes to L1
/// whole -- so the three role cores can share one stream without their events
/// interleaving (`DebugTimestamper.md`). Off unless the mailbox says so:
/// whether ttsim models the timestamper is a question with its own probe, and
/// a register it does not model is fatal there.
fn trace(on: bool, thread: u32, event: u32) {
    if on {
        // SAFETY: a documented, aligned timestamper register; a store has no
        // effect beyond appending the event.
        unsafe { l1_write32(crate::hw::TIMESTAMP, crate::hw::event_128(mailbox::trace::token(thread, event))) };
    }
}

/// Release whatever a failed kernel left a Tensix thread blocked on
/// (`mailbox::UNWEDGE`): post every semaphore that reads zero, in rounds, so
/// a `SEMWAIT` the backend reset did not clear completes -- and any later one
/// in what it had queued behind it. The reset program the runner then pushes
/// initialises every semaphore afresh, so the posts leave nothing behind.
fn unwedge() {
    use crate::hw::SEMAPHORE_ACCESS;
    // Until nothing has consumed a post for 64 rounds running: whatever the
    // thread had queued behind its first wait has run (each later wait taking
    // the next round's post), or it waits on something no post can release.
    // Bounded, so a tile wedged some other way still reaches the reset.
    let (mut quiet, mut rounds) = (0u32, 0u32);
    while quiet < 64 && rounds < 1 << 20 {
        rounds += 1;
        let mut posted = false;
        for i in 0..8u64 {
            let at = SEMAPHORE_ACCESS + 4 * i;
            // SAFETY: the documented semaphore window of this core; a load
            // reads a value, an even store posts.
            unsafe {
                if l1_read32(at) == 0 {
                    l1_write32(at, 0);
                    posted = true;
                }
            }
        }
        quiet = if posted { 0 } else { quiet + 1 };
        publish();
        for _ in 0..256 {
            // Not `spin_loop`: its `pause` is an encoding Blackhole lacks.
            // SAFETY: a no-op.
            unsafe { core::arch::asm!("nop") };
        }
    }
}

/// What a guarded run was armed with (`tt_isa::arch::blackhole::mailbox::guard`).
struct GuardRun {
    deadline: u32,
    grace: u32,
    complete: u32,
    mode: u32,
}

/// Record how far a guarded run got, where the host can read it
/// ([`Guard::stage`]). Fenced, so the breadcrumb is visible even if the very
/// next step hangs this core.
fn crumb(g: Guard, stage: u32) {
    // SAFETY: a fixed aligned word of this role's guard block.
    unsafe { l1_write32(g.stage(), stage) };
    publish();
}

/// One load of Tensix semaphore `i`, its result consumed (`andi`) before the
/// function returns, so no later load starts while this one is outstanding
/// (`ManualTTSync.md`: loads in `PC_BUF_BASE..+0xFFFF` must not overlap).
fn semaphore_load(i: u64) -> u32 {
    // SAFETY: the documented semaphore window of this core; a load reads the
    // value and has no side effect.
    let mut v = unsafe { l1_read32(crate::hw::SEMAPHORE_ACCESS + 4 * i) };
    // SAFETY: an ALU instruction on a register.
    unsafe { core::arch::asm!("andi {v}, {v}, 15", v = inout(reg) v, options(nomem, nostack)) };
    v
}

/// All eight semaphores as one packed word, one nibble each. `raw` loads them
/// back to back, as the first guarded design did; otherwise each is consumed
/// before the next. With `first`, a breadcrumb names the load about to start.
fn semaphore_snapshot(g: Guard, raw: bool, first: bool) -> u32 {
    let mut snapshot = 0u32;
    for i in 0..8u64 {
        if first {
            crumb(g, guard::stage::FIRST_LOAD + i as u32);
        }
        let v = if raw {
            // SAFETY: as `semaphore_load`, without consuming the result.
            unsafe { l1_read32(crate::hw::SEMAPHORE_ACCESS + 4 * i) & 0xf }
        } else {
            semaphore_load(i)
        };
        snapshot |= v << (4 * i);
    }
    snapshot
}

/// Whether the host armed this run as **guarded** (`tt_isa::arch::blackhole::mailbox::guard`),
/// consuming the arming word so a stale one cannot guard a later, unrelated run.
///
/// A guarded program may park its Tensix thread in a Wait Gate (a held mutex, a
/// retrying `ATCAS`, a full or empty `ATINCGETPTR` FIFO). The ordinary
/// end-of-program `wait_for_coprocessor` is a load that stalls inside the
/// memory subsystem until the thread drains, with no way for this core to time
/// it out -- so for these runs it is replaced by [`guard_wait`].
fn guard_armed(mb: Mailbox) -> bool {
    let g = Guard::of(mb);
    // SAFETY: fixed aligned words of the role mailbox's guard block.
    unsafe {
        if l1_read32(g.arm()) != guard::ARMED {
            return false;
        }
        l1_write32(g.arm(), 0);
    }
    crumb(g, guard::stage::ARM_SEEN);
    true
}

/// Read and check an armed run's parameters and clear what a previous run could
/// have left that would read as this program's completion.
fn guard_begin(mb: Mailbox, streamed: bool, looped: bool, dump_rows: u32, program_len: u32) -> GuardRun {
    let g = Guard::of(mb);
    // SAFETY: fixed aligned words of this role's guard block.
    let run = unsafe {
        GuardRun { deadline: l1_read32(g.deadline()), grace: l1_read32(g.grace()), complete: l1_read32(g.complete_semaphore()), mode: l1_read32(g.mode()) }
    };
    if streamed
        || looped
        || dump_rows != 0
        || program_len > guard::MAX_WORDS
        || run.deadline == 0
        || run.deadline > guard::MAX_POLLS
        || run.grace == 0
        || run.grace > guard::MAX_POLLS
        || run.complete >= 8
        || run.mode > guard::PollMode::L1Word as u32
    {
        fail_in(mb, guard::REFUSED);
    }
    crumb(g, guard::stage::PARAMS_OK);
    if run.mode == guard::PollMode::L1Word as u32 {
        // SAFETY: a fixed aligned word of the guard block.
        unsafe { l1_write32(g.complete_word(), 0) };
    } else {
        // A post left over from an earlier run would read as this program's
        // completion: take every one down first (an odd store is a `SEMGET`).
        let at = crate::hw::SEMAPHORE_ACCESS + 4 * run.complete as u64;
        for _ in 0..16 {
            if semaphore_load(run.complete as u64) == 0 {
                break;
            }
            // SAFETY: the semaphore window of this core.
            unsafe { l1_write32(at, 1) };
        }
    }
    crumb(g, guard::stage::CLEARED);
    run
}

/// Publish `snapshot` if it differs from the last one shown.
fn show(g: Guard, snapshot: u32, shown: &mut u32) {
    if snapshot != *shown {
        *shown = snapshot;
        // SAFETY: a fixed aligned word of the guard block.
        unsafe { l1_write32(g.snapshot(), snapshot) };
        publish();
    }
}

/// Wait for a guarded program's completion with a bounded poll.
///
/// How completion is seen depends on the armed [`guard::PollMode`]: the
/// program's last instruction posts a semaphore, which this core reads (every
/// poll all eight, publishing them as one packed word the host can read
/// ([`Guard::snapshot`]); or only the completion semaphore, with the full set
/// every [`guard::LIGHT_SNAPSHOT_EVERY`] polls), or stores a token to an L1 word
/// that this core polls. The semaphore is taken down again once seen (an odd
/// store is a `SEMGET`).
///
/// After `deadline` polls without it the role reports [`guard::BLOCKED`] in its
/// status word, where the host can see it, and keeps polling for up to `grace`
/// more. Every poll also honours the host's release request: the semaphores in
/// the low eight bits of [`Guard::release`] are posted from this core (a store
/// to the semaphore window, which queues behind nothing the blocked thread
/// holds), and the request is cleared and counted. Once the grace runs out the
/// role gives up with [`guard::ABANDONED`] -- *without* ever issuing the
/// coprocessor-drain load that would hang this core behind the stuck thread.
///
/// The count is polls rather than `mcycle`, which ttsim does not model
/// (divergence row 71). The running total is written to [`Guard::polls`] every
/// 16 polls, so a host that sees it frozen knows the loop is not turning.
fn guard_wait(mb: Mailbox, run: &GuardRun) {
    use crate::hw::SEMAPHORE_ACCESS;
    use guard::{PollMode, stage};
    let g = Guard::of(mb);
    crumb(g, stage::POLL_ENTERED);
    let complete = run.complete as u64;
    let (mut total, mut polls, mut blocked, mut released) = (0u32, 0u32, false, 0u32);
    let (mut shown, mut finishing) = (u32::MAX, false);
    loop {
        publish();
        let first = total == 0;
        if finishing {
            // One more full pass: the semaphores are read one after another, so
            // a post that preceded the completion may not be in the last one.
            let s = semaphore_snapshot(g, false, false);
            show(g, s, &mut shown);
            break;
        }
        let done = if run.mode == PollMode::L1Word as u32 {
            // SAFETY: a fixed aligned word of the guard block.
            unsafe { l1_read32(g.complete_word()) == guard::COMPLETE_TOKEN }
        } else if run.mode == PollMode::Light as u32 {
            if first {
                crumb(g, stage::FIRST_LOAD + run.complete);
            }
            let done = semaphore_load(complete) != 0;
            if done || first || total & (guard::LIGHT_SNAPSHOT_EVERY - 1) == 0 {
                let s = semaphore_snapshot(g, false, false);
                show(g, s, &mut shown);
            }
            done
        } else {
            let s = semaphore_snapshot(g, true, first);
            show(g, s, &mut shown);
            (s >> (4 * run.complete)) & 0xf != 0
        };
        if first {
            crumb(g, stage::FIRST_POLL_DONE);
        }
        if done {
            if run.mode == PollMode::L1Word as u32 {
                break;
            }
            // SAFETY: the semaphore window of this core; an odd store is a
            // SEMGET.
            unsafe { l1_write32(SEMAPHORE_ACCESS + 4 * complete, 1) };
            finishing = true;
            continue;
        }
        // SAFETY: a fixed aligned word of the guard block.
        let request = unsafe { l1_read32(g.release()) };
        if request & (guard::RELEASE_MASK | guard::POKE) != 0 {
            if request & guard::POKE != 0 {
                // A store by this core to an L1 word a parked `ATCAS` or
                // `ATINCGETPTR` polls: checked to be one aligned word of the
                // data arena, so a stale or corrupt request cannot write
                // firmware, a mailbox or a program.
                // SAFETY: fixed aligned words of the guard block.
                let (at, value) = unsafe { (l1_read32(g.poke_addr()), l1_read32(g.poke_value())) };
                if at % 4 != 0 || !tt_isa::arch::blackhole::l1::DATA.contains(at as u64, 4) {
                    fail_in(mb, guard::REFUSED);
                }
                // SAFETY: inside the data arena, checked above.
                unsafe { l1_write32(at as u64, value) };
                publish();
            }
            for i in 0..8u64 {
                if request & (1 << i) != 0 {
                    // SAFETY: the semaphore window; an even store posts.
                    unsafe { l1_write32(SEMAPHORE_ACCESS + 4 * i, 0) };
                }
            }
            released += 1;
            // SAFETY: as above; the count first, so a host that sees the
            // request cleared finds it counted.
            unsafe {
                l1_write32(g.released(), released);
                l1_write32(g.release(), 0);
            }
            publish();
        }
        total = total.saturating_add(1);
        polls = polls.saturating_add(1);
        if total & 0xf == 0 {
            // SAFETY: a fixed aligned word of the guard block.
            unsafe { l1_write32(g.polls(), total) };
            publish();
        }
        if !blocked {
            if polls >= run.deadline {
                blocked = true;
                polls = 0;
                // SAFETY: fixed aligned mailbox word.
                unsafe { l1_write32(mb.status(), guard::BLOCKED) };
                crumb(g, stage::BLOCKED);
            }
        } else if polls >= run.grace {
            // SAFETY: as above.
            unsafe { l1_write32(g.polls(), total) };
            fail_in(mb, guard::ABANDONED);
        }
    }
    // SAFETY: as above.
    unsafe { l1_write32(g.polls(), total) };
    crumb(g, stage::POLL_DONE);
    // Every blocking instruction has completed; what follows the post is a
    // program epilogue of instructions that cannot block (the builder in
    // `tt_kernels::atomics` puts the post last).
    wait_for_coprocessor();
    crumb(g, stage::DRAINED);
}

/// Run the staged-program runner over `mb`; a role's own core reports there.
fn run_in<Riscv, Thread>(mb: Mailbox) -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    // SAFETY: written once before the runner starts, by this core.
    crate::disable_gathering();
    // SAFETY: fixed aligned mailbox locations inside L1.
    unsafe { l1_write32(mb.status(), status::RUNNING) };
    publish();
    // SAFETY: as above; written by the host before this core left reset.
    let mut generation = unsafe { l1_read32(mb.generation()) };
    loop {
        let program_len = run_once::<Riscv, Thread>(mb);
        if generation == 0 {
            // The dump is what carries the result; this only says it is complete.
            if mb == Mailbox::single_core() {
                finish(program_len);
            } else {
                // SAFETY: fixed aligned mailbox location inside L1.
                unsafe { l1_write32(mb.status(), status::DONE) };
                publish();
            }
            spin()
        }
        // Resident (`mailbox::GENERATION`): acknowledge, then wait for the next
        // one. The host writes the whole launch message and program before the
        // new generation, and the poll goes through a fence, since nothing the
        // NoC writes invalidates the L0 data cache (`MemoryOrdering.md:59`).
        // SAFETY: fixed aligned mailbox locations inside L1.
        let tracing = || unsafe { l1_read32(mb.trace()) } != 0;
        trace(tracing(), Thread::INDEX, mailbox::trace::ACKED);
        // SAFETY: fixed aligned mailbox locations inside L1.
        unsafe {
            l1_write32(mb.status(), status::DONE);
            l1_write32(mb.ack(), generation);
        }
        publish();
        loop {
            publish();
            // SAFETY: as above.
            let next = unsafe { l1_read32(mb.generation()) };
            if next != 0 && next != generation {
                generation = next;
                break;
            }
        }
        trace(tracing(), Thread::INDEX, mailbox::trace::WOKE);
        // SAFETY: as above.
        unsafe { l1_write32(mb.status(), status::RUNNING) };
        publish();
    }
}

/// One run of the named program: read the launch message, push the program,
/// wait for it to retire, dump `Dst`. Returns the program's length.
fn run_once<Riscv, Thread>(mb: Mailbox) -> u32
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    // SAFETY: fixed, aligned mailbox locations written by the host before this core
    // left reset (or, resident, before it wrote the new generation).
    let thread = unsafe { l1_read32(mb.thread_index()) };
    let fmt = unsafe { l1_read32(mb.dst_access_fmt()) };
    // A loop header leads the program where its length says so
    // (`mailbox::loops::LOOPED`).
    let program_len_word = unsafe { l1_read32(mb.program_len()) };
    let streamed = program_len_word & tt_isa::arch::blackhole::dataflow::STREAMED != 0;
    let looped = program_len_word & mailbox::loops::LOOPED != 0;
    let program_len = program_len_word & tt_isa::arch::blackhole::dataflow::LENGTH_MASK;
    let dump_first = unsafe { l1_read32(mb.dump_row_first()) };
    let dump_rows = unsafe { l1_read32(mb.dump_row_count()) };
    let tracing = unsafe { l1_read32(mb.trace()) } != 0;
    let mut push_window = unsafe { l1_read32(mb.push_window()) };
    let program_addr = unsafe { l1_read32(mb.program_addr()) } as u64;
    // SAFETY: as above.
    if unsafe { l1_read32(mb.unwedge()) } != 0 {
        unwedge();
    }

    // A guarded run (`guard_armed`): the program is short enough that its pushes
    // cannot fill a blocked thread's FIFO, is neither streamed, looped nor
    // dumping, and carries its own bounds. Checked before anything is pushed;
    // the window drain is off because it is a coprocessor-drain load too.
    let guarded = guard_armed(mb);
    let guard_run = if guarded {
        push_window = 0;
        Some(guard_begin(mb, streamed, looped, dump_rows, program_len))
    } else {
        None
    };

    // Bounds are checked here rather than trusted, because a runaway length would
    // push whatever happens to be in L1 into the coprocessor.
    // `thread` is a cross-check rather than a choice: which core this is, is fixed
    // at build time by `Riscv`/`Thread` above. A mismatch means the host started
    // this image somewhere it did not intend, which would otherwise show up as a
    // wrong result from a correctly-executed program.
    if thread != Thread::INDEX || program_len > mailbox::MAX_WORDS || dump_rows > mailbox::DUMP_MAX_ROWS {
        fail_in(mb, panic_code::EXPLICIT);
    }
    // The program (`mailbox::PROGRAM_ADDR`) must lie above the system block,
    // so a stale or corrupt address cannot push firmware or a mailbox. There is
    // no slot fallback: the launch message names the text, it does not carry it.
    if program_addr == 0 || program_addr % 16 != 0 || !tt_isa::arch::blackhole::l1::program_fits(program_addr, program_len as u64 * 4) {
        fail_in(mb, panic_code::EXPLICIT);
    }
    let program = program_addr;

    // Set the shape of the Dst mapping deliberately rather than inheriting whatever
    // reset left behind, exactly as the step 4 firmware does.
    //
    // SAFETY: the host released the Tensix backend before releasing this core, and
    // nothing has been pushed yet, so no Tensix instruction is in flight.
    unsafe {
        // Bank 0, not `cfg::active_bank(thread)`: ttsim maps the whole configuration
        // aperture to a flat `Config` array with the bank hardcoded to zero and no
        // `ThreadConfig` region, so reading the state ID there is fatal. Nothing
        // here changes it and its reset value is 0.
        let field = match Blackhole::dst_access_fmt(Thread::INDEX) {
            Ok(field) => field,
            Err(_) => fail_in(mb, panic_code::EXPLICIT),
        };
        if !field.fits(fmt) {
            fail_in(mb, panic_code::EXPLICIT);
        }
        write_config_field(field, ConfigBank::Bank0, fmt);
    }
    // Configuration is written by RISC-V but read by the coprocessor. Auto TTSync
    // covers the push-then-load direction, not this one, so drain the store queue
    // before pushing anything that depends on the new value.
    publish();

    // This run's MOP Expander configuration (`tt_isa::arch::blackhole::frontend::mop`), loaded
    // once the expander is idle and before anything is pushed that could use
    // it.
    // SAFETY: fixed mailbox words, written by the host before the generation.
    if unsafe { l1_read32(mb.mop_cfg_valid()) } != 0 {
        let mut cfg = [0u32; 9];
        for (k, w) in cfg.iter_mut().enumerate() {
            // SAFETY: as above.
            *w = unsafe { l1_read32(mb.mop_cfg(k as u32)) };
        }
        load_mop_config(&cfg);
    }

    if streamed {
        if looped || dump_rows != 0 {
            fail_in(mb, panic_code::EXPLICIT);
        }
        trace(tracing, Thread::INDEX, mailbox::trace::START);
        if let Err(code) = run_stream::<Riscv, Thread>(program, program_len, push_window, tracing) {
            crate::dataflow::abort_with(code);
            fail_in(mb, code);
        }
        trace(tracing, Thread::INDEX, mailbox::trace::RETIRED);
        return program_len;
    }

    // The block repeats (`mailbox::loops`): each inside the code, and any two
    // disjoint or one inside the other, at most two deep -- checked, since a
    // bad table would push whatever L1 holds.
    let (code, code_len, n) = if looped {
        // SAFETY: the program's first word, inside its checked extent.
        let n = if program_len == 0 { u32::MAX } else { unsafe { l1_read32(program) } };
        if n as usize > mailbox::loops::MAX || n + 1 > program_len {
            fail_in(mb, panic_code::EXPLICIT);
        }
        (program + 4 * (1 + n as u64), program_len - 1 - n, n as usize)
    } else {
        (program, program_len, 0)
    };
    let mut loops = [(0u32, 0u32, 0u32); mailbox::loops::MAX];
    for (k, l) in loops.iter_mut().enumerate().take(n) {
        // SAFETY: inside the header the bound above checked.
        *l = mailbox::loops::decode(unsafe { l1_read32(program + 4 * (1 + k as u64)) });
        if l.0 + l.1 > code_len {
            fail_in(mb, panic_code::EXPLICIT);
        }
    }
    for a in 0..n {
        let mut depth = 0;
        for b in 0..n {
            let (x, y) = (loops[a], loops[b]);
            let (xe, ye) = (x.0 + x.1, y.0 + y.1);
            let disjoint = xe <= y.0 || ye <= x.0;
            let inside = y.0 <= x.0 && xe <= ye && (x.0, x.1) != (y.0, y.1);
            let around = x.0 <= y.0 && ye <= xe && (x.0, x.1) != (y.0, y.1);
            if a != b && !(disjoint || inside || around) {
                fail_in(mb, panic_code::EXPLICIT);
            }
            if a != b && inside {
                depth += 1;
            }
        }
        if depth > 1 {
            fail_in(mb, panic_code::EXPLICIT);
        }
    }

    trace(tracing, Thread::INDEX, mailbox::trace::START);
    {
        let mut push = Pusher::<Riscv, Thread> { program: code, push_window, until_drain: push_window, _p: core::marker::PhantomData };
        push.span(push.start(code_len), code_len, &loops[..n]);
    }

    trace(tracing, Thread::INDEX, mailbox::trace::PUSHED);

    // The pushes above have only reached a FIFO. Wait for them to retire before
    // looking at Dst.
    if let Some(run) = &guard_run {
        crumb(Guard::of(mb), guard::stage::PUSHED);
        guard_wait(mb, run);
    } else {
        wait_for_coprocessor();
    }
    trace(tracing, Thread::INDEX, mailbox::trace::RETIRED);

    let mut row = 0;
    while row < dump_rows {
        let mut column = 0;
        while column < mailbox::DUMP_ROW_WORDS {
            // SAFETY: the coprocessor has retired the program, fmt is a 32-bit
            // shape, and the destination is inside the dump region.
            unsafe {
                let value = read_dst32(dst32_address(dump_first + row, column));
                l1_write32(mb.dump_offset(row, column), value);
            }
            column += 1;
        }
        row += 1;
    }

    program_len
}

fn push_body<Riscv, Thread>(address: u32, length: u32, push_window: u32, last_traced: bool) -> Result<(), u32>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    use tt_isa::arch::blackhole::{dataflow, dm};
    if address == 0 && length == 0 {
        trace(last_traced, Thread::INDEX, mailbox::trace::PUSHED);
        return Ok(());
    }
    if !dataflow::program(address, length) {
        return Err(dm::error::PROGRAM);
    }
    let words = length & !mailbox::loops::LOOPED;
    let read = |offset| unsafe { l1_read32(address as u64 + offset * 4) };
    let count = if length & mailbox::loops::LOOPED != 0 { read(0) } else { 0 };
    if count as usize > mailbox::loops::MAX || (count != 0 && count + 1 > words) {
        return Err(dm::error::PROGRAM);
    }
    let prefix = if length & mailbox::loops::LOOPED != 0 { count + 1 } else { 0 };
    if prefix > words {
        return Err(dm::error::PROGRAM);
    }
    let code_len = words - prefix;
    let mut loops = [(0u32, 0u32, 0u32); mailbox::loops::MAX];
    for (index, entry) in loops.iter_mut().enumerate().take(count as usize) {
        *entry = mailbox::loops::decode(read(1 + index as u64));
        if entry.0 + entry.1 > code_len {
            return Err(dm::error::PROGRAM);
        }
    }
    for (index, current) in loops[..count as usize].iter().enumerate() {
        let mut depth = 0;
        for (other_index, other) in loops[..count as usize].iter().enumerate() {
            if index == other_index {
                continue;
            }
            let end = current.0 + current.1;
            let other_end = other.0 + other.1;
            let inside = other.0 <= current.0 && end <= other_end && (current.0, end) != (other.0, other_end);
            let outside = current.0 <= other.0 && other_end <= end && (current.0, end) != (other.0, other_end);
            if !(end <= other.0 || other_end <= current.0 || inside || outside) {
                return Err(dm::error::PROGRAM);
            }
            if inside {
                depth += 1;
            }
        }
        if depth > 1 {
            return Err(dm::error::PROGRAM);
        }
    }
    let mut push =
        Pusher::<Riscv, Thread> { program: address as u64 + prefix as u64 * 4, push_window, until_drain: push_window, _p: core::marker::PhantomData };
    push.span(push.start(code_len), code_len, &loops[..count as usize]);
    trace(last_traced, Thread::INDEX, mailbox::trace::PUSHED);
    wait_for_coprocessor();
    Ok(())
}

fn run_stream<Riscv, Thread>(program: u64, words: u32, push_window: u32, tracing: bool) -> Result<(), u32>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    use dataflow::{Action, Endpoint, Stream};
    use tt_isa::arch::blackhole::{dataflow, dm};
    let read = |index| unsafe { l1_read32(program + index * 4) };
    if words < 4 || read(0) != dataflow::VERSION || read(3) != Thread::INDEX {
        return Err(dm::error::PROGRAM);
    }
    let count = read(1);
    let capacity = read(2);
    if count == 0 || count > (words - 4) / dataflow::STEP_WORDS || words != 4 + count * dataflow::STEP_WORDS || capacity == 0 || capacity >= 0x8000 {
        return Err(dm::error::PROGRAM);
    }
    for index in 0..count {
        let offset = 4 + index as u64 * dataflow::STEP_WORDS as u64;
        let (address, length) = (read(offset), read(offset + 1));
        if !(address == 0 && length == 0 || dataflow::program(address, length)) || read(offset + 2) != 0 || read(offset + 3) != 0 {
            return Err(dm::error::PROGRAM);
        }
    }
    let capacity = capacity as u16;
    for index in 0..count {
        crate::dataflow::check()?;
        if Thread::INDEX == 0 {
            crate::dataflow::buffer(Stream::Input, Action::Wait, capacity, Endpoint::Unpack, 1)?;
        }
        if Thread::INDEX == 2 {
            crate::dataflow::buffer(Stream::Output, Action::Reserve, capacity, Endpoint::Pack, 3)?;
        }
        let offset = 4 + index as u64 * dataflow::STEP_WORDS as u64;
        push_body::<Riscv, Thread>(read(offset), read(offset + 1), push_window, tracing && index + 1 == count)?;
        if Thread::INDEX == 0 {
            crate::dataflow::buffer(Stream::Input, Action::Pop, capacity, Endpoint::Unpack, 1)?;
        }
        if Thread::INDEX == 2 {
            crate::dataflow::buffer(Stream::Output, Action::Push, capacity, Endpoint::Pack, 3)?;
        }
        // The roles share configuration and semaphores, so each batch starts
        // only once all three have retired the one before. After the last,
        // nothing follows in this region: the mover's `KERNEL_WAIT` joins.
        if index + 1 < count {
            crate::dataflow::retire_batch(Thread::INDEX, index + 1)?;
        } else {
            crate::dataflow::record_batch(Thread::INDEX, count);
        }
    }
    Ok(())
}

/// Pushes ranges of a staged program, its block repeats expanded.
struct Pusher<Riscv, Thread> {
    program: u64,
    push_window: u32,
    /// A countdown rather than `i % push_window`: T2 has no remainder
    /// instruction, and the instruction-set gate refuses one.
    until_drain: u32,
    _p: core::marker::PhantomData<(Riscv, Thread)>,
}

impl<Riscv, Thread> Pusher<Riscv, Thread>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    /// Honour a seed directive (`tt_isa::arch::blackhole::dataflow::seed_directive`)
    /// at the head of the program, and return the first word to push (past it).
    /// The coprocessor is drained, the seed goes to the PRNG seed register by a
    /// full-width RISC-V store, a fence publishes it, and the settling interval
    /// elapses before anything that reads the generator is pushed: the restart
    /// procedure `step91_seeded_prng` validates on both cards (a `WRCFG` seed
    /// write does not restart silicon's stream).
    fn start(&self, code_len: u32) -> u32 {
        use tt_isa::arch::blackhole::dataflow::{SEED_DIRECTIVE, SEED_SETTLE_NOPS, SEED_WORDS};
        // SAFETY: the first words of the staged program, whose length the
        // caller checked.
        if code_len < SEED_WORDS || unsafe { l1_read32(self.program) } != SEED_DIRECTIVE {
            return 0;
        }
        // SAFETY: as above.
        let seed = unsafe { l1_read32(self.program + 4) };
        wait_for_coprocessor();
        // SAFETY: the coprocessor is drained; only the generated full-width
        // seed field is written, and the fence follows before anything
        // dependent on it is pushed.
        unsafe {
            core::ptr::write_volatile(tt_isa::cfg::blackhole::global::PRNG_SEED_Seed_Val.riscv_address(ConfigBank::Bank0) as *mut u32, seed);
        }
        publish();
        for _ in 0..SEED_SETTLE_NOPS {
            // SAFETY: an ordinary RISC-V NOP, which the instruction gate allows.
            unsafe { core::arch::asm!("nop", options(nomem, nostack)) };
        }
        SEED_WORDS
    }

    /// Words `[lo, hi)`, each block repeat inside them its `count` times --
    /// the next one being the first, not yet passed, that lies inside and is
    /// not the span itself; the ones inside it its own call's.
    fn span(&mut self, lo: u32, hi: u32, loops: &[(u32, u32, u32)]) {
        let mut at = lo;
        loop {
            let mut next: Option<(u32, u32, u32)> = None;
            for &l in loops {
                let inside = l.0 >= at && l.0 + l.1 <= hi && (l.0, l.0 + l.1) != (lo, hi);
                if inside && next.is_none_or(|n| l.0 < n.0 || (l.0 == n.0 && l.1 > n.1)) {
                    next = Some(l);
                }
            }
            let Some((start, len, count)) = next else {
                self.linear(at, hi);
                return;
            };
            self.linear(at, start);
            for _ in 0..count {
                self.span(start, start + len, loops);
            }
            at = start + len;
        }
    }

    /// Words `[lo, hi)` as they are.
    fn linear(&mut self, lo: u32, hi: u32) {
        let mut i = lo;
        // Silicon (no push window): sixteen words read, then sixteen pushed, so
        // the loads overlap rather than each push waiting on its own load. One
        // word at a time took ~7.6 cycles a word, eight at a time 3.5, sixteen
        // 2.8 (`silicon_perf::role_push_rate`, card 0) -- and a matmul's unpack
        // and math roles push as fast as their runner can. Sixteen is what fits
        // the registers.
        if self.push_window == 0 {
            while i + 16 <= hi {
                let at = self.program + (i as u64) * 4;
                // SAFETY: sixteen words inside the staged program, whose length
                // was checked by the caller.
                let w: [u32; 16] = core::array::from_fn(|k| unsafe { l1_read32(at + 4 * k as u64) });
                for word in w {
                    // SAFETY: as the loop below.
                    unsafe { push_word::<Riscv, Thread>(word) }
                }
                i += 16;
            }
        }
        while i < hi {
            // SAFETY: the word is inside the staged program, whose length was
            // checked; `Riscv` may push to `Thread`, which the type system
            // checked; the backend is out of reset.
            unsafe { push_word::<Riscv, Thread>(l1_read32(self.program + (i as u64) * 4)) }
            i += 1;
            // Flow control for the simulator (`mailbox::PUSH_WINDOW`): silicon
            // stalls a push into a full FIFO, ttsim kills the process.
            if self.push_window != 0 {
                self.until_drain -= 1;
                if self.until_drain == 0 {
                    wait_for_coprocessor();
                    self.until_drain = self.push_window;
                }
            }
        }
    }
}
