// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The machine IR's vocabulary: the names the machine ops and the passes that
//! read them use.
//!
//! The program itself lives in [`crate::kernel::Kernel`] — one op list plus the
//! slabs the ops name ([`Cb`], [`Dst`], [`LReg`]) — and the op set is
//! [`crate::op::Op`]. This module re-exports those under the names the machine
//! code has always used and keeps what is still only the machine side: the
//! channel constants, the core's own name, the multicast-site layout, and the
//! printed form.

use core::fmt;

use crate::ir::{DType, Dim};
use crate::slab::{Slab, SlabId};
use crate::status::ttStatus;

pub use crate::op::{Bcast, BinarySfpOp, ElwOp, IOp, PackMask, UnarySfpOp};

/// This core's `core_info`: the logical grid coordinate the host wrote before
/// the launch. `x` is at this address, `y` four bytes after it.
pub const CORE_INFO: u32 = tt_isa::arch::blackhole::mailbox::MAILBOX_BASE as u32 + 0x100;
// The launch barrier's word must not land on it: both are host-written words in
// the mailbox page, and a barrier there would be read as a grid coordinate.
const _: () = assert!(CORE_INFO as u64 >= tt_isa::arch::blackhole::mailbox::BARRIER + 4);

/// The same two words on Quasar: its mailbox page is 16 bytes, far below the
/// data arena, so the launch stages the coordinate in a word of its own above
/// the cbs and the ready flag (`runtime::QUASAR_CORE_INFO`).
pub const QUASAR_CORE_INFO: u32 = 0x10_0010;

pub use crate::kernel::{CbId as Cb, Core, DstId as Dst, LRegId as LReg, Target};

/// What a `Dst` register holds, and how big it is. The rows a value occupies
/// are on the op ([`crate::op::Op::Sfpload`]'s `at` and so on); this is the
/// register's own element and shape.
pub type DstInfo = crate::kernel::Dst;

/// Everything the machine side knows about one circular buffer.
pub type CbInfo = crate::kernel::Cb;

/// The four words one multicast copy owns in every tile's L1.
///
/// A multicast write reads its data from the sender's L1 and writes it into
/// every receiver's L1, and the receivers have to know when it landed. The
/// words are tt-metal's kernel semaphores (`noc_semaphore_set_multicast`,
/// `noc_semaphore_inc`, `noc_semaphore_wait`):
///
/// - [`McastSite::data`] is the word the sender sets to 1 on every receiver
///   once the page is there;
/// - [`McastSite::credit`] is the sender's word, one per receiver, incremented
///   by each receiver once its page is free again (the back-pressure that keeps
///   the sender from overwriting a page still in use);
/// - [`McastSite::ret`] is the local return word of a receiver's atomic credit
///   increment, which the NIU must be given somewhere (`MEM_NOC_ATOMIC_RET_VAL_ADDR`
///   is address 4 in tt-metal, but a word this compiler owns cannot collide with
///   the reset vector);
/// - [`McastSite::one`] holds 1, the four bytes a semaphore multicast writes.
///
/// The `data` and `one` words are congruent mod 16 because a NoC write needs
/// that; the atomic target and return words only need four-byte alignment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct McastSite {
    /// Byte address of the site's block in every tile's L1.
    pub base: u32,
}

/// The coordinate table's shape: `16` columns (so the index is a shift) by the
/// ten Tensix rows a Blackhole has.
pub const COORD_COLUMNS: u32 = 16;
/// The coordinate table's rows.
pub const COORD_ROWS: u32 = 10;
/// Words in the coordinate table.
pub const COORDS_WORDS: usize = (COORD_COLUMNS * COORD_ROWS) as usize;

impl McastSite {
    /// Bytes one site occupies: the four protocol words, then the scratch the
    /// geometry is computed into. A site is 64-byte aligned, so `arrive` and
    /// `one` are congruent mod 16, which a NoC write requires of a source and
    /// destination pair.
    pub const BYTES: u32 = 96;

    pub const fn data(self) -> u32 {
        self.base
    }

    pub const fn credit(self) -> u32 {
        self.base + 4
    }

    pub const fn ret(self) -> u32 {
        self.base + 8
    }

    pub const fn one(self) -> u32 {
        self.base + 16
    }
}

impl CbInfo {
    /// A cb whose placement has not been decided yet.
    pub fn unplaced(dtype: DType, page: [Dim; 2], len: Dim) -> Self {
        Self {
            dtype,
            page,
            len,
            base: 0,
            page_bytes: crate::ir::page_bytes(dtype, page),
            iface_entry: 0,
        }
    }
}

/// The machine op set, and the text op set it also carries; the enum lives in
/// [`crate::op`].
pub use crate::op::Op as MirOp;


/// How an op uses one lane register. A single instruction reads its operands
/// before it writes its destination, so a destination may share a register with
/// a dying operand; a `ReadWrite` lane is both, like `SFPGT`'s `VD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneUse {
    Read,
    Write,
    ReadWrite,
}

impl LaneUse {
    /// Whether the lane is read.
    pub fn reads(self) -> bool {
        matches!(self, LaneUse::Read | LaneUse::ReadWrite)
    }

    /// Whether the lane is written.
    pub fn writes(self) -> bool {
        matches!(self, LaneUse::Write | LaneUse::ReadWrite)
    }
}

impl MirOp {
    /// Every lane register this op touches, in operand order.
    ///
    /// The one place the lane operands are listed: the allocator's liveness and
    /// renaming, and `optimize::verify`'s lane bounds, all read this. An op
    /// that gains a lane operand and is not added here is caught by
    /// [`MirOp::map_lregs`]'s test, which walks the same table.
    pub fn lreg_params(&self) -> Vec<(LReg, LaneUse)> {
        use LaneUse::*;
        match *self {
            MirOp::Sfpload { lreg, .. } | MirOp::LaneConst { lreg, .. } => vec![(lreg, Write)],
            MirOp::Sfpstore { lreg, .. } => vec![(lreg, Read)],
            MirOp::UnarySfp { a, d, .. } => vec![(a, Read), (d, Write)],
            MirOp::BinarySfp { a, b, d, .. } => vec![(a, Read), (b, Read), (d, Write)],
            MirOp::SfpMov { a, d }
            | MirOp::SfpAbs { a, d, .. }
            | MirOp::SfpCast { a, d, .. }
            | MirOp::SfpExexp { a, d, .. }
            | MirOp::SfpExman { a, d, .. }
            | MirOp::SfpIadd { a, d, .. }
            | MirOp::SfpArecip { a, d, .. }
            | MirOp::SfpStochRnd { a, d, .. } => vec![(a, Read), (d, Write)],
            MirOp::SfpShft { amount, a, d, .. } => {
                vec![(amount, Read), (a, Read), (d, Write)]
            }
            MirOp::SfpSetcc { a, .. } => vec![(a, Read)],
            MirOp::SfpMul24 { a, b, d, .. } => vec![(a, Read), (b, Read), (d, Write)],
            MirOp::SfpMad { a, b, c, d, .. } => {
                vec![(a, Read), (b, Read), (c, Read), (d, Write)]
            }
            // The comparison reads its right-hand lane; with `SET_VD` it writes
            // the result back into it, and with `SET_CC` it only sets the flags.
            MirOp::SfpGt { vc, vd, mod1, .. } | MirOp::SfpLe { vc, vd, mod1, .. } => {
                let use_ = if mod1 & 8 != 0 { ReadWrite } else { Read };
                vec![(vc, Read), (vd, use_)]
            }
            _ => Vec::new(),
        }
    }

    /// Rewrite every lane operand through `f`. The mutable counterpart of
    /// [`MirOp::lreg_params`]: the two list the same lanes, and the test below
    /// holds them to it.
    pub fn map_lregs(&mut self, mut f: impl FnMut(&mut LReg)) {
        match self {
            MirOp::Sfpload { lreg, .. }
            | MirOp::Sfpstore { lreg, .. }
            | MirOp::LaneConst { lreg, .. } => f(lreg),
            MirOp::UnarySfp { a, d, .. }
            | MirOp::SfpAbs { a, d, .. }
            | MirOp::SfpCast { a, d, .. }
            | MirOp::SfpExexp { a, d, .. }
            | MirOp::SfpExman { a, d, .. }
            | MirOp::SfpIadd { a, d, .. }
            | MirOp::SfpArecip { a, d, .. }
            | MirOp::SfpStochRnd { a, d, .. }
            | MirOp::SfpMov { a, d } => {
                f(a);
                f(d);
            }
            MirOp::BinarySfp { a, b, d, .. } | MirOp::SfpMul24 { a, b, d, .. } => {
                f(a);
                f(b);
                f(d);
            }
            MirOp::SfpMad { a, b, c, d, .. } => {
                f(a);
                f(b);
                f(c);
                f(d);
            }
            MirOp::SfpShft { amount, a, d, .. } => {
                f(amount);
                f(a);
                f(d);
            }
            MirOp::SfpSetcc { a, .. } => f(a),
            MirOp::SfpGt { vc, vd, .. } | MirOp::SfpLe { vc, vd, .. } => {
                f(vc);
                f(vd);
            }
            _ => {}
        }
    }
}

/// One kernel's machine program: the ops, in one total order, and what they
/// name.
///
/// The slabs are created by `lower` without any hardware constraint — one `Dst`
/// per value, one lane register per temporary, one cb per buffer — and
/// [`MachineKernel::alloc`] is what brings them inside the hardware's limits.
pub use crate::kernel::Kernel as MachineKernel;

impl MachineKernel {
    /// The `Dst` registers the hardware has: eight in 32-bit mode, sixteen in
    /// 16-bit mode (a 16-bit register is half a 32-bit one).
    pub fn dst_slots(&self) -> u16 {
        if self.dst_is_16_bit { 16 } else { 8 }
    }

    /// Hoist loop-invariant configuration writes out of counted loops, per
    /// core. Runs before [`MachineKernel::alloc`], which reads loop positions.
    pub fn licm(&mut self) -> Result<(), ttStatus> {
        crate::licm::licm(self)
    }

    /// Bring every allocation inside the hardware's limits, in place.
    pub fn alloc(&mut self) -> Result<(), ttStatus> {
        crate::alloc::alloc(self)
    }

    /// Place the cbs in L1, starting at `data_base` (the top of the module's
    /// kernel config block), and build their interface entries.
    pub fn plan_cbs(&mut self, data_base: u32) -> Result<(), ttStatus> {
        crate::alloc::plan_cbs(self, data_base)
    }

    /// Render the module a launch runs; `program_end` is the top of the block
    /// its programs, arguments and fan-out lists were placed in.
    pub fn render(&self, program_end: u32) -> Result<crate::module::Module, ttStatus> {
        crate::compile::render(self, program_end)
    }

    /// Check that every op names a live slab entry, and that an op's rows fit
    /// the register it names.
    pub fn verify(&self) -> Result<(), ttStatus> {
        crate::optimize::verify(self)
    }
}

// ---------------------------------------------------------------------------
// The printed form
// ---------------------------------------------------------------------------

impl fmt::Display for MachineKernel {
    /// The machine kernel as assembly: the allocations first, then every op in
    /// the one order, tagged with the core it runs on.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (id, info) in self.cbs.iter() {
            writeln!(
                f,
                "cb{} = cb {} {},{} x{}",
                id.0,
                info.dtype.name(),
                info.page[0],
                info.page[1],
                info.len
            )?;
        }
        for (id, info) in self.dsts.iter() {
            writeln!(
                f,
                "dst{} = {} {},{}",
                id.0,
                info.dtype.name(),
                info.shape[0],
                info.shape[1]
            )?;
        }
        for (id, reg) in self.lregs.iter() {
            writeln!(f, "lreg{} = lane {} {}", id.0, reg.index, reg.dtype.name())?;
        }
        writeln!(
            f,
            "mode = {}",
            if self.dst_is_16_bit {
                "16-bit"
            } else {
                "32-bit"
            }
        )?;
        for (sem, value) in &self.sems {
            writeln!(f, "sem{sem} = {value}")?;
        }
        // The number is the op's index within its core's stream, which is the
        // tag the encoded listing prints beside each word: a word that runs
        // wrong in a trace leads back to exactly this line.
        let mut nth = [0usize; 5];
        for (core, op) in self.iter() {
            let index = match core {
                Core::Reader => &mut nth[0],
                Core::Unpack => &mut nth[1],
                Core::Math => &mut nth[2],
                Core::Pack => &mut nth[3],
                Core::Writer => &mut nth[4],
            };
            write!(f, "{} #{}: ", core.name(), *index)?;
            *index += 1;
            write_op(f, op)?;
            writeln!(f)?;
        }
        Ok(())
    }
}

impl Core {
    /// The name a program's lines are tagged with.
    pub fn name(self) -> &'static str {
        match self {
            Core::Reader => "reader",
            Core::Unpack => "unpack",
            Core::Math => "math",
            Core::Pack => "pack",
            Core::Writer => "writer",
        }
    }
}

fn lane(reg: LReg) -> String {
    format!("lreg{}", reg.0)
}

fn dst_addr(reg: Dst, at: u32) -> String {
    format!("dst{}[{}]", reg.0, at)
}

fn cb_name(cb: Cb) -> String {
    format!("cb{}", cb.0)
}

fn rx(reg: u8) -> String {
    format!("x{reg}")
}

/// One instruction, in the assembly form: the mnemonic and its operands, the
/// way the encoder's comments name them.
fn write_op(f: &mut dyn fmt::Write, op: &MirOp) -> fmt::Result {
    match *op {
        MirOp::Sfpload {
            lreg,
            reg,
            at,
            dtype,
        } => write!(
            f,
            "sfpload {} <- {}, {}",
            lane(lreg),
            dst_addr(reg, at),
            dtype.name()
        ),
        MirOp::Sfpstore {
            lreg,
            reg,
            at,
            dtype,
        } => write!(
            f,
            "sfpstore {}, {} <- {}",
            dst_addr(reg, at),
            dtype.name(),
            lane(lreg)
        ),
        MirOp::LaneConst { lreg, bits } => write!(f, "laneconst {} = 0x{bits:08x}", lane(lreg)),
        MirOp::UnarySfp { op, a, d } => {
            write!(f, "{} {} -> {}", unary_name(op), lane(a), lane(d))
        }
        MirOp::BinarySfp { op, a, b, d } => write!(
            f,
            "{} {}, {} -> {}",
            binary_name(op),
            lane(a),
            lane(b),
            lane(d)
        ),
        MirOp::SfpMov { a, d } => write!(f, "sfpmov {} -> {}", lane(a), lane(d)),
        MirOp::SfpAbs { mod1, a, d } => write!(f, "sfpabs {mod1} {} -> {}", lane(a), lane(d)),
        MirOp::SfpCast { mod1, a, d } => {
            write!(f, "sfpcast {mod1} {} -> {}", lane(a), lane(d))
        }
        MirOp::SfpExexp { mod1, a, d } => {
            write!(f, "sfpexexp {mod1} {} -> {}", lane(a), lane(d))
        }
        MirOp::SfpExman { mod1, a, d } => {
            write!(f, "sfpexman {mod1} {} -> {}", lane(a), lane(d))
        }
        MirOp::SfpIadd { imm, a, d, mod1 } => {
            write!(f, "sfpiadd {imm:#x}, {} -> {} ({mod1})", lane(a), lane(d))
        }
        MirOp::SfpShft { mod1, amount, a, d } => write!(
            f,
            "sfpshft {mod1}, amount {}, {} -> {}",
            lane(amount),
            lane(a),
            lane(d)
        ),
        MirOp::SfpSetcc { mod1, a } => write!(f, "sfpsetcc {mod1} {}", lane(a)),
        MirOp::SfpEncc {
            first,
            second,
            mod1,
        } => write!(f, "sfpencc {first:#x}, {second} ({mod1})"),
        MirOp::SfpArecip { mod1, a, d } => {
            write!(f, "sfparecip {mod1} {} -> {}", lane(a), lane(d))
        }
        MirOp::SfpMul24 { upper, a, b, d } => write!(
            f,
            "sfpmul24 {} {}, {} -> {}",
            if upper { "high" } else { "low" },
            lane(a),
            lane(b),
            lane(d)
        ),
        MirOp::SfpStochRnd { mod1, a, d } => {
            write!(f, "sfpstochrnd {mod1} {} -> {}", lane(a), lane(d))
        }
        MirOp::SfpMad { mod1, a, b, c, d } => write!(
            f,
            "sfpmad {mod1}, {} * {} + {} -> {}",
            lane(a),
            lane(b),
            lane(c),
            lane(d)
        ),
        MirOp::SfpGt { mod1, fp32, vc, vd } => {
            write!(
                f,
                "sfpgt {mod1}{}, {} > {} -> {}",
                if fp32 { " fp32" } else { "" },
                lane(vd),
                lane(vc),
                lane(vd)
            )
        }
        MirOp::SfpLe { mod1, fp32, vc, vd } => {
            write!(
                f,
                "sfple {mod1}{}, {} <= {} -> {}",
                if fp32 { " fp32" } else { "" },
                lane(vd),
                lane(vc),
                lane(vd)
            )
        }
        MirOp::UnpackConfig {
            unit,
            to_src,
            dtype,
            haloize,
            add_dest_cntr,
            ch1_z_stride,
        } => write!(
            f,
            "unpack_config u{unit} {}{}{} z1stride {ch1_z_stride}{}",
            if to_src { "src" } else { "dst" },
            if haloize { " haloize" } else { "" },
            if add_dest_cntr { " add-dest" } else { "" },
            format_args!(" {}", dtype.name())
        ),
        MirOp::Unpacr {
            unit,
            count,
            flip,
            addr_mode,
        } => write!(
            f,
            "unpacr u{unit} {count}{}{}",
            if flip { " flip" } else { "" },
            if addr_mode == 0 {
                String::new()
            } else {
                format!(" inc{addr_mode:#04x}")
            }
        ),
        MirOp::SetadcxWord { unit, first, count } => {
            write!(f, "setadcxx u{unit} {first}..{}", first + count)
        }
        MirOp::UnpacrWord { unit, flip, .. } => {
            write!(f, "unpacr-word u{unit}{}", if flip { " flip" } else { "" })
        }
        MirOp::UnpacrNopSetDvalid { unit } => {
            write!(f, "unpacr_nop u{unit} set-dvalid zerosrc")        }
        MirOp::Setadczw { u0, u1, z0, z1, .. } => write!(
            f,
            "setadczw{} z0 {:?} z1 {:?}",
            if u0 {
                " u0"
            } else if u1 {
                " u1"
            } else {
                ""
            },
            z0,
            z1
        ),
        MirOp::Setadcx { unit, first, count } => {
            write!(f, "setadcx u{unit} {first}..{}", first + count)
        }
        MirOp::Mvmul {
            reg,
            at,
            addr_mod,
            flip_a,
            flip_b,
            b_transpose,
            ..
        } => write!(
            f,
            "mvmul {}, am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if flip_a { " flip_a" } else { "" },
            if flip_b { " flip_b" } else { "" },
            if b_transpose { " b_t" } else { "" }
        ),
        MirOp::Elw {
            op,
            bcast,
            addr_mod,
            clear,
            accum,
            reg,
            at,
            ..
        } => {
            let clear = if clear != 0 {
                format_args!(" clr{clear}")
            } else {
                format_args!("")
            };
            write!(
                f,
                "elw{} {}, am{addr_mod} {}{clear}{}",
                elw_name(op),
                dst_addr(reg, at),
                bcast_name(bcast),
                if accum { " accum" } else { "" }
            )
        }
        MirOp::Gapool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            reg,
            at,
            ..
        } => write!(
            f,
            "gapool {}, am{addr_mod}{}{}",
            dst_addr(reg, at),
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" }
        ),
        MirOp::Gmpool {
            flip_src_b,
            flip_src_a,
            addr_mod,
            arg_max,
            reg,
            at,
            ..
        } => write!(
            f,
            "gmpool {}, am{addr_mod} argmax{arg_max}{}{}",
            dst_addr(reg, at),
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" }
        ),
        MirOp::Movd2b {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move4_rows,
            transpose,
            reg,
            at,
        } => write!(
            f,
            "movd2b {} -> srcb[{src_row}], am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if move4_rows { " 4rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" },
            if transpose { " transpose" } else { "" }
        ),
        MirOp::Movb2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            move4_rows,
            reg,
            at,
        } => write!(
            f,
            "movb2d srcb[{src_row}] -> {}, am{addr_mod}{}{}{}",
            dst_addr(reg, at),
            if move8_rows { " 8rows" } else { "" },
            if move4_rows { " 4rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" }
        ),
        MirOp::Movb2a {
            src_a_row,
            addr_mod,
            move4_rows,
            src_b_row,
        } => write!(
            f,
            "movb2a srcb[{src_b_row}] -> srca[{src_a_row}], am{addr_mod}{}",
            if move4_rows { " 4rows" } else { "" }
        ),
        MirOp::Mova2d {
            use_dst32b_lo,
            src_row,
            addr_mod,
            move8_rows,
            reg,
            at,
        } => write!(
            f,
            "mova2d srca[{src_row}] -> {}, am{addr_mod}{}{}",
            dst_addr(reg, at),
            if move8_rows { " 8rows" } else { "" },
            if use_dst32b_lo { " lo" } else { "" }
        ),
        MirOp::Trnspsrcb => write!(f, "trnspsrcb"),
        MirOp::Zerosrc {
            zero_val,
            write_mode,
            bank_mask,
            clear_src_b,
            clear_src_a,
        } => write!(
            f,
            "zerosrc{}{}{}{}{}",
            if zero_val { " -inf" } else { "" },
            if write_mode { " single_bank" } else { "" },
            if bank_mask { " both_banks" } else { "" },
            if clear_src_b { " clr_b" } else { "" },
            if clear_src_a { " clr_a" } else { "" }
        ),
        MirOp::AluAccCtrl {
            fp32,
            zero_flag_src,
        } => write!(
            f,
            "alu_acc_ctrl {}{}",
            if fp32 { "fp32" } else { "16b" },
            if zero_flag_src { " keep_denorm" } else { "" }
        ),
        MirOp::SrcAFormat { format } => write!(f, "srca_format {format}"),
        MirOp::Setrwc {
            src_a,
            src_b,
            dst,
            flip_src_a,
            flip_src_b,
            dst_cr,
        } => write!(
            f,
            "setrwc a{src_a} b{src_b} d{dst}{}{}{}",
            if flip_src_a { " flip_a" } else { "" },
            if flip_src_b { " flip_b" } else { "" },
            if dst_cr { " dst_cr" } else { "" }
        ),
        MirOp::ThreadWord { addr, value } => write!(f, "threadword 0x{addr:04x} = {value}"),
        MirOp::Incrwc { src_a, src_b, dst } => {
            write!(f, "incrwc a+{src_a} b+{src_b} d+{dst}")
        }
        MirOp::WaitMatrix => write!(f, "wait_matrix"),
        MirOp::WaitSrcValid => write!(f, "wait_src_valid"),
        MirOp::Setdst { reg } => write!(f, "setdst dst{}", reg.0),
        MirOp::ZeroaccAll => write!(f, "zeroacc all"),
        MirOp::ZeroaccHalf { reg } => write!(f, "zeroacc half of dst{}", reg.0),
        MirOp::SetDstTarget { reg } => write!(f, "setdsttarget dst{}", reg.0),
        MirOp::QuasarPackBase { cb, offset, extra } => {
            write!(f, "quasarpackbase {} +{offset}", cb_name(cb))?;
            match extra {
                Some(reg) => write!(f, " +r{reg}"),
                None => Ok(()),
            }
        }
        MirOp::SetPackConfig {
            dtype,
            mask,
            l1_acc,
        } => {
            write!(
                f,
                "setpackconfig {} {}{}",
                dtype.name(),
                mask_name(mask),
                if l1_acc { " l1_acc" } else { "" }
            )
        }
        MirOp::SetPackOffset { reg, at } => write!(f, "setpackoffset {}", dst_addr(reg, at)),
        MirOp::PackRows { rows, last } => {
            write!(f, "packrows {rows}{}", if last { " last" } else { "" })
        }
        MirOp::QuasarUnpackBase {
            cb,
            unit,
            offset,
            extra,
        } => {
            write!(f, "quasarunpackbase {} u{unit} +{offset}", cb_name(cb))?;
            match extra {
                Some(reg) => write!(f, " +r{reg}"),
                None => Ok(()),
            }
        }
        MirOp::SetDmaReg {
            value,
            target,
            high,
        } => write!(
            f,
            "setdmareg r{value} -> r{target} {}",
            if high { "hi" } else { "lo" }
        ),
        MirOp::Wrcfg { input, cfg } => write!(f, "wrcfg r{input} cfg{cfg}"),
        MirOp::Stallwait { block, cond } => write!(f, "stallwait {block} {cond}"),
        MirOp::Mop {
            template,
            count,
            mask_lo,
        } => write!(f, "mop t{template} n{count} mask {mask_lo:#06x}"),
        MirOp::MopCfg { mask_hi } => write!(f, "mopcfg {mask_hi:#06x}"),
        MirOp::Replay {
            index,
            count,
            exec,
            load,
        } => write!(
            f,
            "replay {index} {count} exec={exec} load={load}"
        ),
        MirOp::WaitUnpacker { unit } => write!(f, "waitunpacker u{unit}"),
        MirOp::WaitPacker => write!(f, "waitpacker"),
        MirOp::Nop => write!(f, "nop"),
        MirOp::CbWait { cb, n } => write!(f, "cbwait {} {}", cb_name(cb), n),
        MirOp::CbPop { cb, n } => write!(f, "cbpop {} {}", cb_name(cb), n),
        MirOp::CbReserve { cb, n } => write!(f, "cbreserve {} {}", cb_name(cb), n),
        MirOp::CbPush { cb, n } => write!(f, "cbpush {} {}", cb_name(cb), n),
        MirOp::Semset { sem, value } => write!(f, "semset {sem} = {value}"),
        MirOp::SemPost { sem } => write!(f, "sempost {sem}"),
        MirOp::SemPostBare { sem } => write!(f, "sempostbare {sem}"),
        MirOp::SemPollBelow { sem, bound } => write!(f, "sempollbelow {sem} below {bound}"),
        MirOp::SemWait { sem, before } => write!(f, "semwait {sem} before {before}"),
        MirOp::SemWaitNoGet { sem, before } => write!(f, "semwaitn {sem} before {before}"),
        MirOp::SemGet { sem } => write!(f, "semget {sem}"),
        MirOp::SemWaitFree { sem } => write!(f, "semwaitfree {sem}"),
        MirOp::TensixSync => write!(f, "tensixsync"),
        MirOp::MopSync => write!(f, "mop_sync"),
        MirOp::Fence => write!(f, "fence"),
        MirOp::RdCfg { gpr, cfg } => write!(f, "rdcfg g{gpr}, {cfg}"),
        MirOp::AddDmaReg { d, a, b } => write!(f, "adddmareg g{d}, g{a}, g{b}"),
        MirOp::L1Post { at } => write!(f, "l1post {at:#x}"),
        MirOp::L1WaitFree { at } => write!(f, "l1waitfree {at:#x}"),
        MirOp::L1Wait { at } => write!(f, "l1wait {at:#x}"),
        MirOp::Repeat { len, count } => write!(f, "repeat {count} x {len}"),
        MirOp::Loop { count } => write!(f, "loop {count}"),
        MirOp::LoopReg { reg } => write!(f, "loop {}", rx(reg)),
        MirOp::Li { reg, value } => write!(f, "li {}, {value}", rx(reg)),
        MirOp::LoadArg { reg, arg } => write!(f, "lw {}, {arg}(a0)", rx(reg)),
        MirOp::Lw { reg, base, at } => write!(f, "lw {}, {at}({})", rx(reg), rx(base)),
        MirOp::Sw { value, base, at } => write!(f, "sw {}, {at}({})", rx(value), rx(base)),
        MirOp::NiuReadsFlushed { received, issued } => {
            write!(
                f,
                "readsflushed {received:#x}({}) == {}",
                rx(crate::riscv::reg::T5),
                rx(issued)
            )
        }
        MirOp::NiuWritesFlushed {
            acked,
            issued,
            outstanding,
        } => write!(
            f,
            "writesflushed {acked:#x}({}) == {} | {outstanding:#x}({}) level",
            rx(crate::riscv::reg::T5),
            rx(issued),
            rx(crate::riscv::reg::T5),
        ),
        MirOp::Increment { reg } => write!(f, "increment {}", rx(reg)),
        MirOp::Addi { d, s, imm } => write!(f, "addi {}, {}, {imm}", rx(d), rx(s)),
        MirOp::Bne { a, b, imm } => write!(f, "bne {}, {}, {imm}", rx(a), rx(b)),
        MirOp::L1PollNonZero { base, reg } => {
            write!(f, "poll ({}) != 0 -> {}", rx(base), rx(reg))
        }
        MirOp::L1PollBelow { base, reg, bound } => {
            write!(f, "poll ({}) >= {} -> {}", rx(base), rx(bound), rx(reg))
        }
        MirOp::IfNonZero { cond } => write!(f, "if {} != 0", rx(cond)),
        MirOp::EndIf => write!(f, "endif"),
        MirOp::LoadCoord { reg, axis } => write!(f, "lw {}, core_info+{}(0)", rx(reg), axis * 4),
        MirOp::CmdbufWrReg {
            buffer,
            register,
            value,
        } => write!(f, "cmdbuf_wr_reg {buffer}, {register}, {}", rx(value)),
        MirOp::CmdbufIssue { buffer } => write!(f, "cmdbuf_issue {buffer}"),
        MirOp::RoccPoll { write, reg } => {
            let name = if write { "wr_sent" } else { "tr_ack" };
            write!(f, "poll {name} {}", rx(reg))
        }
        MirOp::IArith { op, d, a, b } => {
            write!(f, "{} {}, {}, {}", iop_name(op), rx(d), rx(a), rx(b))
        }
        MirOp::Cmov { cond, a, b, d } => {
            write!(f, "cmov {}, {}, {}, {}", rx(d), rx(a), rx(b), rx(cond))
        }
        MirOp::EndLoop => write!(f, "endloop"),
        // A text op prints through its own form; the machine listing never
        // holds one (the lowering removes them all).
        other => write!(f, "{other:?}"),
    }
}

fn unary_name(op: UnarySfpOp) -> &'static str {
    match op {
        UnarySfpOp::Neg => "neg",
        UnarySfpOp::Abs => "abs",
        UnarySfpOp::BitNot => "bitnot",
    }
}

fn binary_name(op: BinarySfpOp) -> &'static str {
    match op {
        BinarySfpOp::Add => "fadd",
        BinarySfpOp::Sub => "fsub",
        BinarySfpOp::Mul => "fmul",
        BinarySfpOp::BitAnd => "and",
        BinarySfpOp::BitOr => "or",
        BinarySfpOp::BitXor => "xor",
        BinarySfpOp::Shl => "shl",
        BinarySfpOp::Shr => "shr",
        BinarySfpOp::IAdd => "iadd",
        BinarySfpOp::ISub => "isub",
        BinarySfpOp::Setexp => "setexp",
    }
}

fn elw_name(op: ElwOp) -> &'static str {
    match op {
        ElwOp::Add => "add",
        ElwOp::Sub => "sub",
        ElwOp::Mul => "mul",
    }
}

fn bcast_name(bcast: Bcast) -> &'static str {
    match bcast {
        Bcast::None => "none",
        Bcast::Row => "row",
        Bcast::Col => "col",
        Bcast::Scalar => "scalar",
    }
}

fn mask_name(mask: PackMask) -> &'static str {
    match mask {
        PackMask::None => "none",
        PackMask::Col => "col",
        PackMask::Row => "row",
    }
}

fn iop_name(op: IOp) -> &'static str {
    match op {
        IOp::Add => "add",
        IOp::Sub => "sub",
        IOp::Mul => "mul",
        IOp::Div => "div",
        IOp::Rem => "rem",
        IOp::And => "and",
        IOp::Or => "or",
        IOp::Xor => "xor",
        IOp::Sll => "sll",
        IOp::Srl => "srl",
        IOp::Max => "max",
        IOp::Min => "min",
        IOp::Slt => "slt",
        IOp::Eq => "eq",
        IOp::Ne => "ne",
    }
}

/// The machine kernel in the order its synchronization allows.
///
/// One line per op: each role's ops keep program order, and every wait comes
/// after the post (semaphore) or push (circular buffer) it can consume, so the
/// role interleaving is read off instead of inferred. `SKAM_ORDER=1` prints it
/// beside the machine kernel.
///
/// The order is one linear extension; a pair the synchronization leaves free
/// keeps the lowering order, so an unconstrained sequence reads as written. A
/// take names the post or push it pairs with: the k-th take of a semaphore
/// takes the earliest post still available (first in, first out), which is the
/// order a counting credit moves in.
pub struct Scheduled<'a> {
    m: &'a MachineKernel,
}

impl MachineKernel {
    /// The kernel in its synchronization order; see [`Scheduled`].
    pub fn scheduled(&self) -> Scheduled<'_> {
        Scheduled { m: self }
    }
}

/// One node of the scheduled order: the role, the op's index in its role's
/// stream, the op, and its position in the lowering order.
type Node = (Core, usize, MirOp, usize);

/// The order `SKAM_ORDER` prints, as data: a verifier reads this instead of the
/// rendering, and a cycle is a count, not a paragraph.
pub(crate) struct Order {
    nodes: Vec<Node>,
    /// Node ids in the order the synchronization allows.
    order: Vec<usize>,
    /// For each node, the post or push it consumes.
    paired: std::collections::BTreeMap<usize, usize>,
    /// Nodes no linear extension reached: they are in a cycle.
    cycles: Vec<usize>,
}

impl Order {
    /// How many ops the synchronization left out. A non-zero count means the
    /// roles' waits close a cycle and the program cannot run as written.
    pub(crate) fn unscheduled(&self) -> usize {
        self.cycles.len()
    }
}

/// Compute the scheduled order; see [`Scheduled`].
pub(crate) fn order(m: &MachineKernel) -> Order {
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BinaryHeap, VecDeque};
    let cores = [
        Core::Reader,
        Core::Unpack,
        Core::Math,
        Core::Pack,
        Core::Writer,
    ];
    let mut nodes: Vec<Node> = Vec::new();
    let mut streams: Vec<Vec<usize>> = vec![Vec::new(); cores.len()];
    let mut id_at: BTreeMap<usize, usize> = BTreeMap::new();
    // `Semset` is a table entry, not an instruction, so it is not a node. It
    // still counts in the stream index: that index is the tag the machine
    // listing and the encoded listing print (`; #N`), and a trace word is
    // looked up by it.
    let mut semsets = vec![0usize; cores.len()];
    for (position, (core, op)) in m.iter().enumerate() {
        let slot = cores.iter().position(|c| *c == core).unwrap_or(0);
        if matches!(op, MirOp::Semset { .. }) {
            semsets[slot] += 1;
            continue;
        }
        let id = nodes.len();
        let index = streams[slot].len() + semsets[slot];
        nodes.push((core, index, *op, position));
        id_at.insert(position, id);
        streams[slot].push(id);
    }
    let n = nodes.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    fn edge(succ: &mut [Vec<usize>], indeg: &mut [usize], from: usize, to: usize) {
        succ[from].push(to);
        indeg[to] += 1;
    }
    for stream in &streams {
        for pair in stream.windows(2) {
            edge(&mut succ, &mut indeg, pair[0], pair[1]);
        }
    }
    // The cross-role edges: a take waits for the post or push it consumes.
    let mut paired: BTreeMap<usize, usize> = BTreeMap::new();
    let mut sems: Vec<(usize, u8, bool)> = Vec::new();
    let mut cbs: Vec<(usize, Cb, bool)> = Vec::new();
    for (_, _, op, position) in nodes.iter() {
        match *op {
            MirOp::SemPost { sem } | MirOp::SemPostBare { sem } => sems.push((*position, sem, true)),
            MirOp::SemWait { sem, .. }
            | MirOp::SemWaitNoGet { sem, .. }
            | MirOp::SemGet { sem } => sems.push((*position, sem, false)),
            MirOp::CbPush { cb, .. } => cbs.push((*position, cb, true)),
            MirOp::CbWait { cb, .. } | MirOp::CbPop { cb, .. } => cbs.push((*position, cb, false)),
            _ => {}
        }
    }
    let mut sem_posts: BTreeMap<u8, VecDeque<usize>> = BTreeMap::new();
    for (position, sem, post) in sems {
        let id = id_at[&position];
        if post {
            sem_posts.entry(sem).or_default().push_back(id);
        } else if let Some(from) = sem_posts.get_mut(&sem).and_then(VecDeque::pop_front) {
            edge(&mut succ, &mut indeg, from, id);
            paired.insert(id, from);
        }
    }
    let mut cb_posts: BTreeMap<Cb, VecDeque<usize>> = BTreeMap::new();
    for (position, cb, post) in cbs {
        let id = id_at[&position];
        if post {
            cb_posts.entry(cb).or_default().push_back(id);
        } else if let Some(from) = cb_posts.get_mut(&cb).and_then(VecDeque::pop_front) {
            edge(&mut succ, &mut indeg, from, id);
            paired.insert(id, from);
        }
    }
    // A linear extension, ties broken by the lowering order.
    let mut ready: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for (id, node) in nodes.iter().enumerate() {
        if indeg[id] == 0 {
            ready.push(Reverse((node.3, id)));
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, id))) = ready.pop() {
        order.push(id);
        for &next in &succ[id] {
            indeg[next] -= 1;
            if indeg[next] == 0 {
                ready.push(Reverse((nodes[next].3, next)));
            }
        }
    }
    let cycles = (0..n).filter(|id| indeg[*id] != 0).collect();
    Order {
        nodes,
        order,
        paired,
        cycles,
    }
}

impl fmt::Display for Scheduled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let o = order(self.m);
        // Loop nesting depth per core slot, for indentation only.
        let mut depths = [0usize; 5];
        for &id in &o.order {
            let (core, local, op, _) = o.nodes[id];
            let slot = core as usize;
            let mut depth = depths[slot];
            if let MirOp::EndLoop = op {
                depth = depth.saturating_sub(1);
                depths[slot] = depth;
            }
            let indent = " ".repeat(depth * 2);
            write!(f, "{indent}{:<6} #{:<5} ", core.name(), local)?;
            write_op(f, &op)?;
            writeln!(f)?;
            if let Some(from) = o.paired.get(&id) {
                let (p_core, p_local, p_op, _) = o.nodes[*from];
                write!(
                    f,
                    "{}{:<6} #{:<5} ^ pairs {} #{} ",
                    " ".repeat(depth * 2 + 2),
                    "",
                    "",
                    p_core.name(),
                    p_local
                )?;
                write_op(f, &p_op)?;
                writeln!(f)?;
            }
            if let MirOp::Loop { .. } = op {
                depths[slot] += 1;
            }
        }
        if !o.cycles.is_empty() {
            writeln!(
                f,
                "--- {} ops are not reachable: their synchronization is a cycle ---",
                o.cycles.len()
            )?;
            for &id in &o.cycles {
                let (core, local, op, _) = o.nodes[id];
                write!(f, "{:<6} #{:<5} ", core.name(), local)?;
                write_op(f, &op)?;
                writeln!(f, "   [cycle]")?;
            }
        }
        Ok(())
    }
}
