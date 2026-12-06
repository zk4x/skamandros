// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! RV32IM encoders and a tiny assembler.
//!
//! The mover programs are real RISC-V: loops are backward branches, addresses
//! are computed in registers. Values that fit `u32` are materialised with
//! `lui`/`addi`; the assembler patches branch immediates at `finish`.

use tt_isa::arch::blackhole::Blackhole;
use tt_isa::arch::quasar::Quasar;
use tt_isa::arch::{Arch, Specials};

/// Register numbers the programs use.
///
/// The executor calls a program as a function and promises it only the
/// caller-saved registers (`firmware/src/bin/exec_b.rs`), so `gp`, `tp`, `ra`
/// and `s2`..`s11` are off limits. `s0`/`s1` are the third loop counter pair
/// (the caller-saved set is spent on the launch arguments, the CB table, the
/// two inner counters and the expression pool), and a program that takes them
/// saves and restores them on the executor's stack, as [`callee_save`] does.
pub mod reg {
    pub const ZERO: u8 = 0;
    pub const A0: u8 = 10;
    pub const A1: u8 = 11;
    pub const A2: u8 = 12;
    pub const A3: u8 = 13;
    pub const A4: u8 = 14;
    pub const A5: u8 = 15;
    pub const A6: u8 = 16;
    pub const A7: u8 = 17;
    pub const T0: u8 = 5;
    pub const T1: u8 = 6;
    pub const T2: u8 = 7;
    pub const T3: u8 = 28;
    pub const T4: u8 = 29;
    pub const T5: u8 = 30;
    pub const T6: u8 = 31;
    pub const S0: u8 = 8;
    pub const S1: u8 = 9;
    /// The rest of the callee-saved bank (x18..x27). The third, fourth and
    /// fifth loop levels are `s0`/`s1`, `s2`/`s3`, `s4`/`s5`; the mover keeps
    /// its request temporaries in what is left.
    pub const S2: u8 = 18;
    pub const S3: u8 = 19;
    pub const S4: u8 = 20;
    pub const S5: u8 = 21;
    pub const S6: u8 = 22;
    pub const S7: u8 = 23;
    pub const S8: u8 = 24;
    pub const S9: u8 = 25;
    /// The read-plan registers (`RequestPlan::setup` in `lower.rs`): a copy's
    /// page size and units per page, held across its requests. No other
    /// emitter names them; the mover's bracket saves and restores them.
    pub const S10: u8 = 26;
    pub const S11: u8 = 27;
    /// The caller's stack pointer, used only to bracket a callee-saved pair.
    pub const SP: u8 = 2;
}

fn r_type(funct7: u32, rs2: u8, rs1: u8, funct3: u32, rd: u8, opcode: u32) -> u32 {
    (funct7 << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (u32::from(rd) << 7)
        | opcode
}

fn i_type(imm: i32, rs1: u8, funct3: u32, rd: u8, opcode: u32) -> u32 {
    let imm = (imm as u32) & 0xfff;
    (imm << 20) | (u32::from(rs1) << 15) | (funct3 << 12) | (u32::from(rd) << 7) | opcode
}

fn s_type(imm: i32, rs2: u8, rs1: u8, funct3: u32, opcode: u32) -> u32 {
    let imm = imm as u32;
    ((imm >> 5) & 0x7f) << 25
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | ((imm & 0x1f) << 7)
        | opcode
}

fn b_type(imm: i32, rs2: u8, rs1: u8, funct3: u32, opcode: u32) -> u32 {
    let imm = imm as u32;
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3f) << 25)
        | (u32::from(rs2) << 20)
        | (u32::from(rs1) << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xf) << 8)
        | (((imm >> 11) & 1) << 7)
        | opcode
}

fn u_type(imm20: u32, rd: u8, opcode: u32) -> u32 {
    (imm20 << 12) | (u32::from(rd) << 7) | opcode
}

/// `jalr rd, rs1, imm`: jump to `rs1 + imm`, linking into `rd`. A Quasar
/// mover's boot image is selected by its hart id, so the jump target is in a
/// register.
pub fn jalr(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 0, rd, 0x67)
}

/// `csrr rd, csr` (`csrrs rd, csr, x0`).
pub fn csrr(rd: u8, csr: u32) -> u32 {
    i_type(csr as i32, 0, 2, rd, 0x73)
}

/// `mhartid`: the hart's own index. On Quasar the movers boot from one shared
/// image, so the mover's index is how it finds its own program.
pub const MHARTID: u32 = 0xF14;

pub fn lui(rd: u8, imm20: u32) -> u32 {
    u_type(imm20, rd, 0x37)
}

pub fn addi(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 0, rd, 0x13)
}

pub fn ori(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 6, rd, 0x13)
}

pub fn slli(rd: u8, rs1: u8, shamt: u32) -> u32 {
    r_type(0, shamt as u8, rs1, 1, rd, 0x13)
}

pub fn srli(rd: u8, rs1: u8, shamt: u32) -> u32 {
    r_type(0, shamt as u8, rs1, 5, rd, 0x13)
}

pub fn add(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 0, rd, 0x33)
}

pub fn sub(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0x20, rs2, rs1, 0, rd, 0x33)
}

pub fn and(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 7, rd, 0x33)
}

pub fn or(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 6, rd, 0x33)
}

pub fn mul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(1, rs2, rs1, 0, rd, 0x33)
}

pub fn div(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(1, rs2, rs1, 4, rd, 0x33)
}

pub fn rem(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(1, rs2, rs1, 6, rd, 0x33)
}

pub fn xor(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 4, rd, 0x33)
}

pub fn sll(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 1, rd, 0x33)
}

/// `srl`: a logical right shift, filling with zeros from the sign bit.
pub fn srl(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 5, rd, 0x33)
}

pub fn lw(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 2, rd, 0x03)
}

pub fn lhu(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 5, rd, 0x03)
}

pub fn sw(rs2: u8, rs1: u8, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 2, 0x23)
}

pub fn sh(rs2: u8, rs1: u8, imm: i32) -> u32 {
    s_type(imm, rs2, rs1, 1, 0x23)
}

/// Branch if `rs1 >= rs2`, unsigned: the exit test of a loop whose back edge
/// is the long `bgeu`/`jal` pair.
pub fn bgeu(rs1: u8, rs2: u8, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 7, 0x63)
}

/// `bltu rs1, rs2, off`: unsigned below.
pub fn bltu(rs1: u8, rs2: u8, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 6, 0x63)
}

/// `jal rd, off`: the J-type jump, a +-1 MiB displacement. A loop edge whose
/// body is larger than a B-type branch's +-4 KiB uses it (`x86`-style long
/// branch): `bgeu` skips over a `jal` back to the top, and the zero-trip test
/// skips over a `jal` to the end.
pub fn jal(rd: u8, imm: i32) -> u32 {
    let imm = imm as u32;
    (((imm >> 20) & 1) << 31)
        | (((imm >> 1) & 0x3ff) << 21)
        | (((imm >> 11) & 1) << 20)
        | (((imm >> 12) & 0xff) << 12)
        | (u32::from(rd) << 7)
        | 0x6f
}

pub fn bne(rs1: u8, rs2: u8, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 1, 0x63)
}

/// `beq rs1, rs2, off`: branch-if-equal, the level's "nothing outstanding"
/// edge.
pub fn beq(rs1: u8, rs2: u8, imm: i32) -> u32 {
    b_type(imm, rs2, rs1, 0, 0x63)
}

/// `andi rd, rs1, imm`: the low-byte mask of a mover's 8-bit NIU level.
pub fn andi(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 7, rd, 0x13)
}

/// `slt rd, rs1, rs2`: 1 when `rs1 < rs2` as signed two's complement, else 0.
/// This is the scalar comparison: a `bool` scalar is `1`/`0` in a GPR, so the
/// result needs no widening.
pub fn slt(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 2, rd, 0x33)
}

/// `sltu rd, rs1, rs2`: the unsigned form (`snez` is `sltu rd, x0, rs`).
pub fn sltu(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0, rs2, rs1, 3, rd, 0x33)
}

/// `sltiu rd, rs1, imm`: the immediate unsigned compare (`seqz` is `sltiu
/// rd, rs, 1`).
pub fn sltiu(rd: u8, rs1: u8, imm: i32) -> u32 {
    i_type(imm, rs1, 3, rd, 0x13)
}

/// `max rd, rs1, rs2`: the Zbb signed maximum, one instruction.
pub fn max(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0x05, rs2, rs1, 6, rd, 0x33)
}

/// `min rd, rs1, rs2`: the Zbb signed minimum, one instruction.
pub fn min(rd: u8, rs1: u8, rs2: u8) -> u32 {
    r_type(0x05, rs2, rs1, 4, rd, 0x33)
}

/// `ret`: `jalr x0, 0(x1)`.
pub fn ret() -> u32 {
    0x0000_8067
}

/// Save the callee-saved registers a role program uses: `addi sp, sp, -4n`,
/// then one `sw` each.
///
/// The executor calls a program as a function (`firmware/src/bin/exec_b.rs`:
/// "It may use the caller-saved registers only"), so the callee-saved bank
/// belongs to the caller -- the third loop level's `s0`/`s1`, and whatever the
/// mover's request temporaries take from it. `sp` is valid because that call is
/// an ordinary Rust call with a stack in the core's local data RAM.
pub fn callee_save(regs: &[u8]) -> Vec<u32> {
    let bytes = 4 * regs.len() as i32;
    let mut out = vec![addi(reg::SP, reg::SP, -bytes)];
    for (i, reg) in regs.iter().enumerate() {
        out.push(sw(*reg, reg::SP, (regs.len() - 1 - i) as i32 * 4));
    }
    out
}

/// Undo [`callee_save`], in the opposite order.
pub fn callee_restore(regs: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(regs.len() + 1);
    for (i, reg) in regs.iter().enumerate() {
        out.push(lw(*reg, reg::SP, (regs.len() - 1 - i) as i32 * 4));
    }
    out.push(addi(reg::SP, reg::SP, 4 * regs.len() as i32));
    out
}

/// Block this core until the Tensix coprocessor has finished every instruction
/// the thread has pushed, so that what it wrote to L1 is visible to this core
/// and to the NoC (`ManualTTSync.md`).
///
/// A pushed `STALLWAIT` does not do this for a core store: it holds back later
/// *pushed* instructions, and the core runs straight on to its next `sw`/`sh`.
/// The circular-buffer push after a pack is such a store, and the consumer on
/// another core polls that counter, so the push has to wait here.
///
/// The sequence is the firmware's: start the manual sync with a store, then the
/// load that blocks until it completes, consumed by an `and` so it cannot be
/// dropped (`ManualTTSync.md`; no other load in the PC buffer range may start
/// until this one finishes).
pub fn coprocessor_done(a: &mut Asm) {
    let check = match Blackhole::SPECIALS {
        Specials::Blackhole(specials) => specials.coprocessor_done_check,
        // The constant is the Blackhole *type*'s, whatever chip the program is
        // for; a Quasar program calls [`coprocessor_done_quasar`].
        Specials::Quasar => unreachable!("Blackhole::SPECIALS is Blackhole's"),
    };
    coprocessor_done_at(a, check);
}

/// [`coprocessor_done`] for a Quasar TRISC.
///
/// Quasar's `pc_buf_base` is `PCBUFFER_BASE`, `0x0081_0000`
/// (`tt_t6_trisc_map.h:22`), and the same store-then-load is tt-metal's
/// `tensix_sync()` there: it writes `pc_buf_base[1]` and reads it back, which
/// "will block until we're idle" (`tt_llk_quasar/common/inc/ckernel.h:154-163`).
pub fn coprocessor_done_quasar(a: &mut Asm) {
    coprocessor_done_at(a, Quasar::PC_BUF_BASE + 4);
}

fn coprocessor_done_at(a: &mut Asm, check: u64) {
    a.li(reg::T0, check as u32);
    a.word(sw(reg::ZERO, reg::T0, 0));
    a.word(lw(reg::T1, reg::T0, 0));
    a.word(and(reg::T1, reg::T1, reg::ZERO));
}

/// Inline circular-buffer sync: the four tt-metal `dataflow_api.h` operations as
/// straight-line RISC-V over a [`LocalCBInterface`] table in L1.
///
/// The layout is tt-metal's `LocalCBInterface` (`circular_buffer_interface.h`),
/// 8 words: `fifo_size`, `fifo_limit`, `fifo_page_size`, `fifo_num_pages`,
/// `fifo_rd_ptr`, `fifo_wr_ptr`, `tiles_acked_received` (acked low 16,
/// received high 16), `fifo_wr_tile_ptr`. `reserve_back` and `wait_front` poll
/// and do not advance a pointer; `push_back`/`pop_front` advance the pointer and
/// its counter, wrapping only at `fifo_limit`.
///
/// Unlike tt-metal's `cb_addr_shift = 4`, the interface here holds **bytes**:
/// the host writes it and only these programs read it, so the 16-byte-unit
/// encoding buys nothing. The unpack/pack base conversion shifts at its use site.
pub mod cb {
    use super::*;
    use crate::status::ttStatus;

    /// Byte offsets of the `LocalCBInterface` fields.
    pub const SIZE: i32 = 0;
    pub const LIMIT: i32 = 4;
    pub const PAGE_SIZE: i32 = 8;
    pub const NUM_PAGES: i32 = 12;
    pub const RD_PTR: i32 = 16;
    pub const WR_PTR: i32 = 20;
    /// `tiles_acked` (low 16) and `tiles_received` (high 16) share this word.
    pub const COUNTERS: i32 = 24;
    /// Bytes per interface entry.
    pub const STRIDE: u32 = 32;
    /// Entries in the table. tt-metal's `NUM_CIRCULAR_BUFFERS` is 64 on
    /// Blackhole (32 on Wormhole, whose TRISC memory is the limit), and that
    /// 64 is the size of a *software* array — `extern thread_local
    /// CBInterface cb_interface[NUM_CIRCULAR_BUFFERS]`
    /// (`internal/circular_buffer_interface.h:117`) — read by this firmware,
    /// not by a hardware index field. **192 is ours**: a fused body's
    /// intermediates are one cb a copy (a page hands off per read), the
    /// four-stage linear block declares 127, and the lowering stages three
    /// pages of its own for the FPU's computed operands (`lower.rs`, the
    /// `plan.staged` pages), so that body needs 130 and 128 is two short. 192
    /// leaves 62 entries for a body's unrolled depth to grow into; the table
    /// is two of these (live and pristine) in the data arena, so 192 costs
    /// 12 KiB against tt-metal's 4.
    pub const COUNT: u32 = 192;

    fn base_of(a: &mut Asm, base: u8, cb: u32, out: u8) -> Result<(), ttStatus> {
        if cb >= COUNT {
            return Err(crate::status::internal_bug(
                "a circular buffer id past the interface table",
            ));
        }
        a.word(addi(out, base, (cb * STRIDE) as i32));
        Ok(())
    }

    /// `cb_reserve_back(cb, n)`: poll until `num_pages - (received - acked) >= n`.
    ///
    /// Every poll flushes the L0 data cache first, as tt-metal's does:
    /// `cb_reserve_back` calls `invalidate_l1_cache` at the top of its loop
    /// (`dataflow_api.h:404-421`), which is `fence` on Blackhole
    /// (`tt-1xx/risc_common.h:153-157`). The counter is written by another
    /// core, and a load of L1 can be served stale from the L0 cache
    /// (`MemoryOrdering.md:59-60`); the `0x0ff0_000f` below is `fence`, the
    /// word a RISC-V assembler emits for it.
    ///
    /// The difference is truncated to 16 bits because the counters are the two
    /// halves of one L1 word (`COUNTERS`): tt-metal keeps it in a `uint16_t`
    /// (`dataflow_api.h:421-424`, `free_space_pages_wrap`), so `received` and
    /// `acked` wrap together at 65,536. Widened to 32 bits, a consumer that has
    /// acked every page while the producer has already pushed the next one reads
    /// `pages - (0 - 65535)` = 65,536 free pages and writes into a full ring.
    pub fn reserve_back(
        a: &mut Asm,
        base: u8,
        cb: u32,
        n: u32,
        s: [u8; 3],
    ) -> Result<(), ttStatus> {
        let [p, t, u] = s;
        base_of(a, base, cb, p)?;
        let top = a.fresh_label();
        a.label(top.clone());
        a.word(0x0ff0_000f);
        a.word(lhu(u, p, COUNTERS + 2));
        a.word(lhu(t, p, COUNTERS));
        a.word(sub(u, u, t));
        a.word(slli(u, u, 16));
        a.word(srli(u, u, 16));
        a.word(lw(t, p, NUM_PAGES));
        a.word(sub(t, t, u));
        a.li(u, n);
        a.bltu_label(t, u, top);
        Ok(())
    }

    /// `cb_wait_front(cb, n)`: poll until `received - acked >= n`.
    ///
    /// No cache flush in the loop: this copies tt-metal's asymmetry, whose
    /// `cb_wait_front` polls without `invalidate_l1_cache`
    /// (`dataflow_api.h:474-484`) where `cb_reserve_back` polls with it.
    ///
    /// The difference is truncated to 16 bits for the same reason as
    /// [`reserve_back`]: tt-metal assigns it to a `uint16_t`
    /// (`dataflow_api.h:479-484`), and the counters wrap together at 65,536.
    pub fn wait_front(a: &mut Asm, base: u8, cb: u32, n: u32, s: [u8; 3]) -> Result<(), ttStatus> {
        let [p, t, u] = s;
        base_of(a, base, cb, p)?;
        let top = a.fresh_label();
        a.label(top.clone());
        a.word(lhu(u, p, COUNTERS + 2));
        a.word(lhu(t, p, COUNTERS));
        a.word(sub(u, u, t));
        a.word(slli(u, u, 16));
        a.word(srli(u, u, 16));
        a.li(t, n);
        a.bltu_label(u, t, top);
        Ok(())
    }

    /// `cb_push_back(cb, n)`: `received += n`, advance the write pointer.
    pub fn push_back(a: &mut Asm, base: u8, cb: u32, n: u32, s: [u8; 4]) -> Result<(), ttStatus> {
        let [p, t, u, v] = s;
        base_of(a, base, cb, p)?;
        a.li(t, n);
        a.word(lhu(u, p, COUNTERS + 2));
        a.word(add(u, u, t));
        a.word(sh(u, p, COUNTERS + 2));
        advance(a, p, WR_PTR, t, v);
        bump_progress(a, t, u);
        Ok(())
    }

    /// `cb_pop_front(cb, n)`: `acked += n`, advance the read pointer.
    pub fn pop_front(a: &mut Asm, base: u8, cb: u32, n: u32, s: [u8; 4]) -> Result<(), ttStatus> {
        let [p, t, u, v] = s;
        base_of(a, base, cb, p)?;
        a.li(t, n);
        a.word(lhu(u, p, COUNTERS));
        a.word(add(u, u, t));
        a.word(sh(u, p, COUNTERS));
        advance(a, p, RD_PTR, t, v);
        bump_progress(a, t, u);
        Ok(())
    }

    /// Bump this tile's progress counter (`crate::device::PROGRESS`) once, at a
    /// completed page circular-buffer operation.
    ///
    /// The host's launch wait samples the sum of these words across the grid and
    /// declares a stall when it stops moving (`Device::await_word`). The bump is
    /// here, on the circular-buffer operation, and not in a wait loop: a counter that moved while
    /// a role was blocked would be no evidence of progress at all.
    ///
    /// Cost, per circular-buffer operation: six instructions and one `fence`. `lui`/`addi` build
    /// the word's address, `lw`/`addi`/`sw` increment it, and the `fence`
    /// (`0x0ff0_000f`, the same word `reserve_back` polls with) invalidates the
    /// L0 data cache so the load reads L1 rather than the core's own stale copy
    /// — without it, a core whose line never invalidates would rewrite the same
    /// value forever and look stalled while it worked. A circular-buffer operation moves at least
    /// one page (>= 1 KiB) over DRAM or the NoC, hundreds of cycles at the least,
    /// so this is well under one percent of a circular-buffer operation; it is an estimate, not a
    /// measurement, until the card runs it.
    fn bump_progress(a: &mut Asm, t: u8, u: u8) {
        a.word(0x0ff0_000f);
        a.li(t, crate::device::PROGRESS as u32);
        a.word(lw(u, t, 0));
        a.word(addi(u, u, 1));
        a.word(sw(u, t, 0));
    }

    /// `*ptr += n * page_size`, wrapping at `fifo_limit` (tt-metal: the pointer
    /// never passes the limit; reaching it resets by `fifo_size`).
    fn advance(a: &mut Asm, p: u8, ptr: i32, n: u8, scratch: u8) {
        a.word(lw(scratch, p, PAGE_SIZE));
        a.word(mul(scratch, scratch, n));
        a.word(lw(n, p, ptr));
        a.word(add(n, n, scratch));
        a.word(sw(n, p, ptr));
        a.word(lw(scratch, p, LIMIT));
        let done = a.fresh_label();
        a.bne_label(n, scratch, done.clone());
        a.word(lw(scratch, p, SIZE));
        a.word(sub(n, n, scratch));
        a.word(sw(n, p, ptr));
        a.label(done);
    }

    /// The interface words, ready to be written into L1.
    pub fn interface(
        fifo_addr: u32,
        size: u32,
        page_size: u32,
        num_pages: u32,
    ) -> Result<[u32; 8], ttStatus> {
        if !(size > 0 && page_size > 0 && size % page_size == 0) {
            return Err(crate::status::internal_bug(
                "a circular buffer's interface is not a whole number of pages",
            ));
        }
        Ok([
            size,
            fifo_addr + size,
            page_size,
            num_pages,
            fifo_addr,
            fifo_addr,
            0,
            0,
        ])
    }
}

/// A program under construction: words, labels, and the branch fixups that
/// name them.
#[derive(Default)]
pub struct Asm {
    words: Vec<u32>,
    labels: Vec<(String, usize)>,
    fixups: Vec<(usize, String, Fixup)>,
}

#[derive(Clone, Copy)]
enum Fixup {
    Branch { funct3: u32, rs1: u8, rs2: u8 },
}

impl Asm {
    /// Append one encoded word.
    pub fn word(&mut self, w: u32) -> usize {
        self.words.push(w);
        self.words.len() - 1
    }

    /// Materialise `imm` in `rd` (`lui`+`addi`, sign-correct).
    pub fn li(&mut self, rd: u8, imm: u32) {
        let imm = imm as i32;
        let hi = (imm.wrapping_add(0x800) >> 12) as u32;
        let lo = imm - (hi as i32) * 4096;
        self.word(lui(rd, hi & 0xfffff));
        self.word(addi(rd, rd, lo));
    }

    /// Record `name` at the current word.
    pub fn label(&mut self, name: impl Into<String>) {
        self.labels.push((name.into(), self.words.len()));
    }

    /// A label name no earlier one uses.
    pub fn fresh_label(&mut self) -> String {
        format!(".L{}", self.labels.len())
    }

    pub fn bne_label(&mut self, rs1: u8, rs2: u8, label: impl Into<String>) {
        let at = self.word(0);
        self.fixups.push((
            at,
            label.into(),
            Fixup::Branch {
                funct3: 1,
                rs1,
                rs2,
            },
        ));
    }

    /// `beq rs1, rs2, label`, patched at `finish`.
    pub fn beq_label(&mut self, rs1: u8, rs2: u8, label: impl Into<String>) {
        let at = self.word(0);
        self.fixups.push((
            at,
            label.into(),
            Fixup::Branch {
                funct3: 0,
                rs1,
                rs2,
            },
        ));
    }

    pub fn bltu_label(&mut self, rs1: u8, rs2: u8, label: impl Into<String>) {
        let at = self.word(0);
        self.fixups.push((
            at,
            label.into(),
            Fixup::Branch {
                funct3: 6,
                rs1,
                rs2,
            },
        ));
    }

    /// Patch every fixup and return the words. An unknown label is an error,
    /// never a silently zero branch.
    pub fn finish(mut self) -> Result<Vec<u32>, String> {
        for (at, label, kind) in std::mem::take(&mut self.fixups) {
            let Some(&(_, target)) = self.labels.iter().find(|(name, _)| *name == label) else {
                return Err(format!("no label `{label}`"));
            };
            let delta = (target as i64 - at as i64) * 4;
            let delta =
                i32::try_from(delta).map_err(|_| format!("branch to `{label}` is out of range"))?;
            self.words[at] = match kind {
                Fixup::Branch { funct3, rs1, rs2 } => b_type(delta, rs2, rs1, funct3, 0x63),
            };
        }
        Ok(self.words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_encodings() {
        // `addi x1, x0, 1`
        assert_eq!(addi(1, 0, 1), 0x0010_0093);
        // `ret`
        assert_eq!(ret(), 0x0000_8067);
        // `sw x28, 0x40(x0)`: s-type split, imm[11:5] = 2.
        assert_eq!(sw(28, 0, 0x40), 0x05c0_2023);
        // `bne x1, x0, -4`
        assert_eq!(bne(1, 0, -4), 0xfe00_9ee3);
    }

    #[test]
    fn li_is_sign_correct() {
        // 0x800 is the carry case: `lui` must step to 1 and `addi` subtract.
        assert_eq!(lui(5, 1), 0x0000_12b7);
        assert_eq!(addi(5, 5, -2048), 0x8002_8293);
    }

    #[test]
    fn a_backward_branch_patches() {
        let mut a = Asm::default();
        a.label("top");
        a.word(addi(reg::T0, reg::T0, -1));
        a.bne_label(reg::T0, reg::ZERO, "top");
        let words = a.finish().expect("patched");
        assert_eq!(words.len(), 2);
        // The branch targets the word before it: -4 bytes.
        assert_eq!(words[1], bne(reg::T0, reg::ZERO, -4));
    }

    #[test]
    fn an_unknown_label_is_an_error() {
        let mut a = Asm::default();
        a.bne_label(reg::T0, reg::ZERO, "nowhere");
        assert!(a.finish().is_err());
    }

    /// `lhu`/`sh` are the loads and stores the CB counters need; the tt-metal
    /// counter word is two `u16`s, so the sync cannot widen them to 32 bits.
    #[test]
    fn the_cb_counter_access_is_halfword() {
        assert_eq!(lhu(reg::T0, reg::A6, 26), 0x01a8_5283);
        assert_eq!(sh(reg::T0, reg::A6, 26), 0x0058_1d23);
    }

    /// The interface table has tt-metal's `LocalCBInterface` shape: 8 words,
    /// 32 apart, with the cb's two pointers starting at the FIFO base.
    #[test]
    fn the_interface_is_tt_metals_local_cb_interface() {
        let words = cb::interface(0x1000, 0x1000, 0x400, 4).expect("the interface encodes");
        assert_eq!(words, [0x1000, 0x2000, 0x400, 4, 0x1000, 0x1000, 0, 0]);
        assert_eq!(cb::STRIDE, 32);
        assert_eq!(cb::RD_PTR, 16);
        assert_eq!(cb::WR_PTR, 20);
        assert_eq!(cb::COUNTERS, 24);
    }

    /// The four operations assemble, poll with a backward branch and keep every
    /// address inside the 32-entry table.
    #[test]
    fn the_four_cb_syncs_assemble() {
        let mut a = Asm::default();
        cb::reserve_back(&mut a, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        cb::push_back(&mut a, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2, reg::T6]);
        cb::wait_front(&mut a, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        cb::pop_front(&mut a, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2, reg::T6]);
        let words = a.finish().expect("the syncs assemble");
        assert!(words.len() > 16);
        // The first instruction addresses entry 3 of the table: 3 * 32 = 96.
        assert_eq!(words[0], addi(reg::T0, reg::A6, 96));

        // `reserve_back` flushes the L0 data cache at the top of every poll;
        // `wait_front` does not, which is tt-metal's asymmetry.
        let mut r = Asm::default();
        cb::reserve_back(&mut r, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        let r = r.finish().expect("reserve_back assembles");
        assert_eq!(r[1], 0x0ff0_000f);
        let mut w = Asm::default();
        cb::wait_front(&mut w, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        let w = w.finish().expect("wait_front assembles");
        assert_ne!(w[1], 0x0ff0_000f);
    }

    /// The counters are the two halves of one word and wrap at 65,536, so the
    /// poll truncates `received - acked` to 16 bits: tt-metal keeps it in a
    /// `uint16_t` (`dataflow_api.h:421-424`, `:479-484`). Widened to 32 bits,
    /// `received = 0, acked = 65535` reads 65,536 free pages and the producer
    /// writes into a full ring — measured on the card as one corrupted answer
    /// page every 65,536 pushes.
    #[test]
    fn the_cb_poll_truncates_the_counter_difference() {
        let truncate = [slli(reg::T2, reg::T2, 16), srli(reg::T2, reg::T2, 16)];
        let mut r = Asm::default();
        cb::reserve_back(&mut r, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        let r = r.finish().expect("reserve_back assembles");
        assert_eq!(r[4], sub(reg::T2, reg::T2, reg::T1));
        assert_eq!(r[5..7], truncate);
        // The truncation must land before the free-space arithmetic.
        assert_eq!(r[7], lw(reg::T1, reg::T0, cb::NUM_PAGES));

        let mut w = Asm::default();
        cb::wait_front(&mut w, reg::A6, 3, 1, [reg::T0, reg::T1, reg::T2]);
        let w = w.finish().expect("wait_front assembles");
        assert_eq!(w[3], sub(reg::T2, reg::T2, reg::T1));
        assert_eq!(w[4..6], truncate);
    }
}
