// The data mover, shared by RISCV B's image (`bin/dm_b.rs`) and RISCV NC's
// (`bin/dm_nc.rs`): each binary defines `M`, its `tt_isa::arch::blackhole::dm::Mover` -- the
// mailbox, list buffer, scratch and trace chunk it uses -- and includes this.
// Protocol and layout are `tt_isa::arch::blackhole::dm`, which the host shares.

use tt_firmware::{l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::arch::blackhole::dm::{self, op, Descriptor, Entry};
use tt_isa::arch::blackhole::mailbox::offset;
use tt_isa::arch::blackhole::noc::niu::{DramMove, Niu, TxnId};

const TXN: TxnId = match TxnId::new(if IS_NC { dm::TXN_NC } else { dm::TXN_B }) {
    Some(t) => t,
    None => panic!(),
};

fn rd(addr: u64) -> u32 {
    // SAFETY: every address used is an aligned word of the mover's mailbox, its
    // list, its scratch slot, or a destination slot `Entry::decode` placed
    // inside L1.
    unsafe { l1_read32(addr) }
}

fn wr(addr: u64, v: u32) {
    // SAFETY: as `rd`, or the timestamper's `TIMESTAMP` register, where a
    // store only appends an event.
    unsafe { l1_write32(addr, v) }
}

/// Whether this image is RISCV NC's. B is a reader and NC the writer
/// (`dm::Mover::permits`): the write path, and with it every use of NoC #1
/// for writes, is compiled into NC's image alone.
const IS_NC: bool = matches!(M.core, tt_isa::tensix::Core::NC);

/// The entry the other direction would run, which this mover refuses
/// (`Mover::permits`, which the host checks lists against too): NC runs
/// writes, waits and CB operations only, B everything but GDDR writes. Const, so
/// each image drops the other's arms.
const fn reader_only() -> Result<(), u32> {
    if IS_NC {
        Err(dm::error::DIRECTION)
    } else {
        Ok(())
    }
}

/// Where writes go out, and this tile's coordinate as NoC #1 names it: set
/// per list by [`list_settings`], read per write. With `alternate`, `niu`
/// flips after each write entry (`dm::write_noc::ALTERNATE`). NC's only, as
/// its writes are. In local data RAM, as the `noc` module's state is.
#[derive(Copy, Clone)]
struct Writes {
    niu: Niu,
    alternate: bool,
    me1: (u8, u8),
}

#[link_section = ".local"]
static mut WRITES: Writes = Writes {
    niu: Niu::Noc0,
    alternate: false,
    me1: (0, 0),
};

fn writes() -> &'static mut Writes {
    // SAFETY: one core, no interrupts, and no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(WRITES) }
}

/// Issue one descriptor's bytes as NIU requests of at most 16 KiB, without
/// waiting for them. Every request's range is a sub-range of the checked
/// descriptor, so it is inside the channel and inside L1, with the congruence
/// preserved. Reads go out on NoC #0; writes on NoC #0 from B, and from NC on
/// the NIU the host chose (`M.at(dm::WRITE_NOC)`), each out of the endpoint its
/// channel prefers for that NoC (`DramChannel::preferred`).
#[link_section = ".text.hot"]
fn issue(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    if !IS_NC && d.op == op::READ {
        return issue_via::<false>(me, d);
    }
    // B only reads and NC only writes (`Mover::permits`): the write path is
    // NC's alone, and NC has no read path.
    if IS_NC && d.op != op::READ {
        issue_write(me, d)
    } else {
        Err(dm::error::DIRECTION)
    }
}

/// [`issue`]'s writes, NC's: through the NIU the host chose, out of the read
/// path (`.text.warm`: after the hot code and both NIUs' issue, `sections.x`).
#[link_section = ".text.warm"]
#[inline(never)]
fn issue_write(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    let w = *writes();
    if w.alternate {
        writes().niu = if w.niu == Niu::Noc0 {
            Niu::Noc1
        } else {
            Niu::Noc0
        };
    }
    if w.niu == Niu::Noc1 {
        issue_via::<true>(w.me1, d)
    } else {
        issue_via::<false>(me, d)
    }
}

/// One descriptor's requests through NoC #1 (`NOC1`) or NoC #0.
#[inline(always)]
fn issue_via<const NOC1: bool>(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    let niu = if NOC1 { Niu::Noc1 } else { Niu::Noc0 };
    // The whole descriptor checked once; each request then only encoded.
    let mv = DramMove::new(d.range, d.l1, d.op != op::READ, me, TXN, niu)
        .map_err(|_| dm::error::ALIGNMENT)?;
    // B's reads on NoC #0 only, and only when the host chose the fast path
    // (`dm::READ_FAST`): each request then writes just the initiator words
    // that changed (`noc::issue_read`). One loop either way, so the image
    // holds one copy of the move's checks and encoding.
    let fast = !NOC1 && !IS_NC && noc::read_fast();
    for r in mv.words() {
        if fast {
            noc::room_for_read(TXN);
            noc::issue_read(
                r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, TXN,
            );
        } else {
            noc::issue_dram_on::<NOC1>(
                r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, TXN,
            );
        }
    }
    Ok(())
}

/// What the host may change between lists: the in-flight cap, on B the read
/// path (`dm::READ_FAST`) and, on NC, the NIU the writes go out on.
fn list_settings() {
    noc::set_cap(TXN, rd(M.at(dm::IN_FLIGHT_CAP)));
    if !IS_NC {
        noc::set_read_path(rd(M.at(dm::READ_FAST)) != 0);
        return;
    }
    let mode = rd(M.at(dm::WRITE_NOC));
    let w = writes();
    w.niu = if mode == dm::write_noc::NOC1 {
        Niu::Noc1
    } else {
        Niu::Noc0
    };
    w.alternate = mode == dm::write_noc::ALTERNATE;
}

/// The tile counter's low word, which ttsim models (divergence row 54). The
/// clock `noc` times waits for room under the in-flight cap with: read only
/// when a request has to wait.
fn wall_clock() -> u32 {
    rd(tt_firmware::hw::WALL_CLOCK_L)
}

/// After a list: if any of its requests waited for room under the in-flight
/// cap, add them where the host reads them (`M.at(dm::THROTTLE_STALLS)`,
/// `THROTTLE_CYCLES`) and, in a traced list, record one `THROTTLE` event with
/// the cycles. `seen` is what was published last. One compare per list when
/// nothing waited.
fn publish_stalls(seen: &mut noc::Stalls, traced: bool) {
    let now = noc::stalls();
    if now.count != seen.count {
        stalled(*seen, now, traced);
        *seen = now;
    }
}

#[cold]
#[inline(never)]
fn stalled(seen: noc::Stalls, now: noc::Stalls, traced: bool) {
    use tt_isa::arch::blackhole::mailbox::trace as ev;
    let cycles = now.cycles.wrapping_sub(seen.cycles);
    wr(
        M.at(dm::THROTTLE_STALLS),
        rd(M.at(dm::THROTTLE_STALLS)).wrapping_add(now.count.wrapping_sub(seen.count)),
    );
    wr(
        M.at(dm::THROTTLE_CYCLES),
        rd(M.at(dm::THROTTLE_CYCLES)).wrapping_add(cycles),
    );
    trace(traced, ev::THROTTLE, cycles.min(ev::DETAIL_MAX));
}

/// Record `event` through the tile's timestamper, if this list is traced
/// (`M.at(dm::TRACE)`). One 128-bit event per store, so the mover's events and the
/// role runners' share one stream without interleaving.
fn trace(on: bool, event: u32, detail: u32) {
    use tt_isa::arch::blackhole::mailbox::trace as ev;
    use tt_firmware::hw as ts;
    if on {
        wr(
            ts::TIMESTAMP,
            ts::event_128(ev::token_with(ev::MOVER, event, detail)),
        );
    }
}

/// Run one descriptor to completion: issue, then drain.
#[link_section = ".text.hot"]
fn run(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    issue(me, d)?;
    noc::wait(TXN);
    Ok(())
}

/// What this image tells the host it can do ([`dm::CAPS`]). The host does not
/// emit encoded reads, so the image advertises only the base capability.
const CAPS: u32 = dm::caps::VALID;

/// Run one list entry. The host sends descriptor moves (`READ`/`WRITE`), host
/// moves (`HOST_READ`/`HOST_WRITE`) and `WAIT`; every other entry form is
/// refused by name instead of running a path this driver never emits.
#[link_section = ".text.hot"]
fn exec(me: (u8, u8), usable: u32, w: [u32; 8]) -> Result<(), u32> {
    match Entry::decode(usable, w)? {
        Entry::Move { descriptor, .. } => issue(me, descriptor),
        Entry::Wait => {
            noc::wait(TXN);
            publish();
            Ok(())
        }
        Entry::Host {
            write,
            host_lo,
            host_hi,
            l1,
            len,
        } => {
            reader_only()?;
            host_move(me, write, host_lo, host_hi, l1, len);
            Ok(())
        }
        _ => Err(dm::error::OP),
    }
}

/// `dm::op::HOST_READ` / `HOST_WRITE`: the move's requests to the PCIe tile,
/// in flight like any other move's.
#[cold]
#[inline(never)]
fn host_move(me: (u8, u8), write: bool, host_lo: u32, host_hi: u32, l1: u32, len: u32) {
    let mv = tt_isa::arch::blackhole::noc::niu::HostMove {
        host_lo,
        host_hi,
        l1,
        len,
        write,
        me,
        txn: TXN,
    };
    for r in mv.words() {
        noc::issue_host(r, TXN);
    }
}

/// Read list entry `i` of the buffer.
fn entry_at(at: u64) -> [u32; 8] {
    let mut w = [0u32; 8];
    for (k, word) in w.iter_mut().enumerate() {
        *word = rd(at + k as u64 * 4);
    }
    w
}

/// Run the list at `M.list`, entry by entry ([`exec`]). An op record
/// (`dm::record`) is expanded here, on the tile, into the entries the host
/// would otherwise have sent, and each runs exactly as a sent one would --
/// through `Entry::decode` and every refusal in it.
///
/// With `M.at(dm::TRACE)` set, the list, and each entry or record in it, is
/// bracketed by timestamper events (`tt_isa::arch::blackhole::mailbox::trace`); a record's
/// expanded moves are not, so the events per list stay bounded by its length.


/// Run the `count` entries from buffer entry `first`.
fn run_list_at(me: (u8, u8), usable: u32, first: u32, count: u32) -> Result<(), u32> {
    if count > dm::LIST_MAX || first + count > dm::LIST_MAX {
        return Err(dm::error::LENGTH);
    }
    run_entries(me, usable, M.list + first as u64 * dm::ENTRY_BYTES, count)
}

static mut TRACE_DEPTH: u32 = 0;

/// The `count` entries at `base` in L1, in order, each run by [`exec`].
#[link_section = ".text.hot"]
#[inline(never)]
fn run_entries(me: (u8, u8), usable: u32, base: u64, count: u32) -> Result<(), u32> {
    use tt_isa::arch::blackhole::mailbox::trace as ev;
    let mode = rd(M.at(dm::TRACE));
    let traced = mode != 0;
    let outer = traced && unsafe { TRACE_DEPTH == 0 };
    if traced {
        unsafe {
            TRACE_DEPTH += 1;
        }
    }
    trace(outer, ev::LIST_BEGIN, count);
    let result = (|| {
        for i in 0..u64::from(count) {
            let head = entry_at(base + i * dm::ENTRY_BYTES);
            // `trace_mode::LISTS` leaves the reads out, so they keep the untraced path.
            let entry_traced = traced && !(mode == dm::trace_mode::LISTS && head[0] == op::READ);
            trace(entry_traced, ev::ENTRY_BEGIN, head[0]);
            if let Err(code) = exec(me, usable, head) {
                wr(M.mailbox + offset::RESULT, head[0]);
                return Err(code);
            }
            trace(entry_traced, ev::ENTRY_END, head[0]);
        }
        noc::wait(TXN);
        Ok(())
    })();
    if traced {
        unsafe {
            TRACE_DEPTH -= 1;
        }
    }
    if result.is_ok() {
        trace(outer, ev::LIST_END, count);
    }
    result
}

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // Gathering off, as on every role (`tt_firmware::disable_gathering`).
    tt_firmware::disable_gathering();
    // What this image was built to do, before the host's first list.
    wr(M.at(dm::CAPS), CAPS);
    let me = (rd(M.at(dm::MY_X)) as u8, rd(M.at(dm::MY_Y)) as u8);
    if IS_NC {
        *writes() = Writes {
            niu: Niu::Noc0,
            alternate: false,
            me1: noc::me(Niu::Noc1),
        };
    }
    let usable = rd(M.at(dm::USABLE));
    let mut beat: u32 = 0;
    noc::set_clock(wall_clock);
    let mut stalls = noc::stalls();
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        // The host's descriptor arrives over the NoC, which does not invalidate
        // the L0 data cache (MemoryOrdering.md:59): every poll through a fence.
        publish();
        // Compared against DONE in L1 rather than a local copy, so the whole
        // of the mover's state is the mailbox, which the host can read and reset.
        // The queue first: lists the host enqueued, in order, until one
        // fails (which stops the queue until the host restarts the mover).
        let done = rd(M.at(dm::QUEUE_DONE));
        if done != rd(M.at(dm::QUEUE_HEAD)) && rd(M.at(dm::QUEUE_ERROR)) == dm::error::NONE {
            list_settings();
            let slot = rd(M.at(dm::QUEUE_SLOTS) + (done % dm::QUEUE_LEN) as u64 * 4);
            let result = run_list_at(me, usable, slot & 0xffff, slot >> 16);
            publish_stalls(&mut stalls, rd(M.at(dm::TRACE)) != 0);
            // Everything the list moved has landed before it is reported.
            publish();
            match result {
                Ok(()) => wr(M.at(dm::QUEUE_DONE), done.wrapping_add(1)),
                Err(code) => {
                    wr(M.at(dm::QUEUE_ERROR_AT), done.wrapping_add(1));
                    wr(M.at(dm::QUEUE_ERROR), code);
                }
            }
            publish();
            continue;
        }
        let seq = rd(M.at(dm::SEQ));
        if seq == 0 || seq == rd(M.at(dm::DONE)) {
            continue;
        }
        list_settings();
        let result = if rd(M.at(dm::OP)) == op::LIST {
            run_list_at(me, usable, 0, rd(M.at(dm::LEN)))
        } else {
            Descriptor::decode(
                usable,
                rd(M.at(dm::OP)),
                rd(M.at(dm::CHANNEL)),
                rd(M.at(dm::PORT)),
                rd(M.at(dm::DRAM_OFFSET)),
                rd(M.at(dm::L1_ADDR)),
                rd(M.at(dm::LEN)),
            )
            .and_then(|d| run(me, d))
        };
        publish_stalls(&mut stalls, rd(M.at(dm::TRACE)) != 0);
        if let Err(code) = result {
            if matches!(rd(M.at(dm::OP)), op::SHARED | op::CALL) {
                tt_firmware::dataflow::abort_with(code);
            }
        }
        wr(M.at(dm::ERROR), result.err().unwrap_or(dm::error::NONE));
        // The data is in L1 (a read) or acknowledged by the DRAM tile (a write,
        // response-marked) before DONE is published.
        publish();
        wr(M.at(dm::DONE), seq);
        publish();
    }
}
