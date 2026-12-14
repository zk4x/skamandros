// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The machine IR: what each of the five cores executes, and the hardware it
//! names.
//!
//! [`MachineKernel`] is one interleaved op list plus the allocations the ops
//! name: the circular buffers ([`Cb`]), the `Dst` registers ([`Dst`]) and the
//! lane registers ([`LReg`]). Lowering creates them *unconstrained* — one `Dst`
//! per value, however many that is — and [`MachineKernel::alloc`] maps them
//! into what the hardware has. No op holds a buffer, a register or a layout:
//! it holds the id of one of the three slabs, so a pass can rename what an op
//! touches without touching the op.

use core::fmt;

use crate::ir::{DType, Dim};
use crate::slab::{Slab, SlabId};
use crate::status::ttStatus;

/// One unary SFPU instruction: a lane register into another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnarySfpOp {
    Neg,
    Abs,
    BitNot,
}

/// One binary SFPU instruction: two lane registers into a third.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinarySfpOp {
    Add,
    Sub,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
    /// `d = a << b`, the logical left shift by the amount in lane `b`.
    Shl,
    /// `d = a >> b`, the logical right shift by the amount in lane `b`. The
    /// encoding negates the amount in `b`'s own lane, so `b` is scratch.
    Shr,
    /// `d = a + b` over two's complement integers.
    IAdd,
    /// `d = a - b` over two's complement integers.
    ISub,
    /// `d = a` with `d`'s exponent field replaced by `b & 0xff`.
    Setexp,
}

/// The FPU's elementwise binary set: `ELWADD`, `ELWSUB`, `ELWMUL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElwOp {
    Add,
    Sub,
    Mul,
}

/// Which part of `SrcB` the FPU broadcasts to every row of `SrcA`'s face.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bcast {
    /// No broadcast: `SrcB` is read row for row, the plain `ELWADD` form.
    None,
    Row,
    Col,
    Scalar,
}

/// An integer operation the roles compute with RISC-V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Sll,
    Srl,
    /// The signed maximum (Zbb `max`, one instruction).
    Max,
    /// The signed minimum (Zbb `min`, one instruction).
    Min,
    /// Comparisons, producing `1`/`0` in the destination: the scalar form of
    /// `bool` (a datapath lane is `-1`/`0` instead).
    Slt,
    Eq,
    Ne,
}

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

/// The edge mask a pack applies: which elements of each 32x32 tile survive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackMask {
    /// Every element of the tile.
    None,
    /// Only row 0: one value per column, the rest zero.
    Col,
    /// Only column 0: one value per row, the rest zero.
    Row,
}

/// A writable lane register (`SFPLOAD`/`SFPSTORE` address `L0..L7`). An id
/// into [`MachineKernel::lregs`]; `lower` mints one per temporary and `alloc`
/// maps them onto the eight the hardware has.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LReg(pub u16);

/// A `Dst` register: one 32x32 tile region of the accumulator file. An id into
/// [`MachineKernel::dsts`]; `lower` mints one per value, `alloc` maps them onto
/// the eight (32-bit mode) or sixteen (16-bit mode) the hardware has.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Dst(pub u16);

impl Dst {
    /// `Dst` rows one register holds in 32-bit mode: a 32x32 tile of 16-lane
    /// rows, two rows per tile row.
    pub const ROWS: u32 = 64;
}

/// A circular buffer id: an entry of the `LocalCBInterface` table. An id into
/// [`MachineKernel::cbs`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cb(pub u16);

macro_rules! slab_id {
    ($ty:ty, $zero:expr) => {
        impl From<usize> for $ty {
            fn from(value: usize) -> Self {
                Self(value as _)
            }
        }

        impl From<$ty> for usize {
            fn from(value: $ty) -> Self {
                value.0 as usize
            }
        }

        impl SlabId for $ty {
            const ZERO: Self = Self($zero);

            fn inc(&mut self) {
                self.0 += 1;
            }
        }
    };
}

slab_id!(LReg, 0);
slab_id!(Dst, 0);
slab_id!(Cb, 0);

impl From<LReg> for u32 {
    fn from(reg: LReg) -> u32 {
        u32::from(reg.0)
    }
}

impl From<Dst> for u32 {
    fn from(reg: Dst) -> u32 {
        u32::from(reg.0)
    }
}

impl From<Cb> for u32 {
    fn from(cb: Cb) -> u32 {
        u32::from(cb.0)
    }
}

/// The core a [`MirOp`] runs on.
///
/// The two movers are RISC-V programs of their own (`Core::Reader` and
/// `Core::Writer`), and the three compute cores are T0/T1/T2. The order is the
/// order `render` lays the five programs out in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Core {
    Reader,
    Unpack,
    Math,
    Pack,
    Writer,
}

/// What a `Dst` register holds, and how big it is. The rows a value occupies
/// are on the op ([`MirOp::Sfpload`]'s `at` and so on); this is the register's
/// own element and shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DstInfo {
    pub dtype: DType,
    /// The element shape: `32,32` for a tile register.
    pub shape: [Dim; 2],
}

/// Everything the machine side knows about one circular buffer. The id an op
/// names is the slab position; this is what the cb *is*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CbInfo {
    pub dtype: DType,
    /// One page's shape.
    pub page: [Dim; 2],
    /// Pages in the cb.
    pub len: Dim,
    /// The cb's first page in L1, assigned by [`MachineKernel::plan_cbs`].
    pub base: u32,
    /// Bytes in one page.
    pub page_bytes: u32,
    /// The `LocalCBInterface` entry that describes this cb, assigned by
    /// [`MachineKernel::plan_cbs`].
    pub iface_entry: u32,
}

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

/// One instruction of a core's program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirOp {
    /// `SFPLOAD`: `Dst` row into a lane register.
    Sfpload {
        lreg: LReg,
        reg: Dst,
        at: u32,
        dtype: DType,
    },
    /// `SFPSTORE`: lane register into a `Dst` row.
    Sfpstore {
        lreg: LReg,
        reg: Dst,
        at: u32,
        dtype: DType,
    },
    /// `SFPLOADI` twice: the two halves of `bits` into every lane of `lreg`.
    LaneConst { lreg: LReg, bits: u32 },
    /// One unary SFPU instruction; the operand is a lane register.
    UnarySfp { op: UnarySfpOp, a: LReg, d: LReg },
    /// One binary SFPU instruction; both operands are lane registers.
    BinarySfp {
        op: BinarySfpOp,
        a: LReg,
        b: LReg,
        d: LReg,
    },
    /// `SFPMOV`: one lane into another, unchanged.
    SfpMov { a: LReg, d: LReg },
    /// `SFPABS`: the magnitude of `a`. `mod1` 0 negates a two's complement
    /// word (and leaves `INT_MIN` alone), 1 clears the sign bit of an FP32.
    SfpAbs { mod1: u32, a: LReg, d: LReg },
    /// `SFPCAST`: one conversion mode, lanewise. `mod1` 0 is
    /// `INT32_TO_FP32_RNE`, 2 `SM32_TO_INT32`, 3 `INT32_TO_SM32`.
    SfpCast { mod1: u32, a: LReg, d: LReg },
    /// `SFPEXEXP`: `a`'s exponent field, as an integer. `mod1` is the
    /// instruction's mode word: bit 3 is the "no debias" bit and bits 1:0 pick
    /// the condition-code source (2 is "sign/complement").
    SfpExexp { mod1: u32, a: LReg, d: LReg },
    /// `SFPEXMAN`: `a`'s mantissa field, as an integer. `mod1` 1 (`PAD9`) is
    /// the fraction alone; 0 puts the implicit one in bit 23.
    SfpExman { mod1: u32, a: LReg, d: LReg },
    /// `SFPIADD`: `d = a + imm` (or `a + VC` when `mod1`'s argument bit is
    /// clear), with `a` in the instruction's `VC` slot. Modifier 4 is
    /// "leave the lane flags alone", 2 the two's-complement `VC - VD` form.
    SfpIadd {
        imm: u32,
        a: LReg,
        d: LReg,
        mod1: u32,
    },
    /// `SFPSHFT`: `d = a` shifted by the amount in `amount`'s lane. `mod1` 2
    /// is the arithmetic (sign-extending) right shift; without it the shift is
    /// logical.
    SfpShft {
        mod1: u32,
        amount: LReg,
        a: LReg,
        d: LReg,
    },
    /// `SFPSETCC`: set the lane condition mask from `a`. It writes no lane, so
    /// the op has no destination: `VD` is only the backdoor-load gate, and the
    /// encoder passes 0 there.
    SfpSetcc { mod1: u32, a: LReg },
    /// `SFPENCC`: enable, disable or reset the lane condition mask. Bit 0 of
    /// `first` sets it, bit 1 resets every lane's flag.
    SfpEncc { first: u32, second: u32, mod1: u32 },
    /// `SFPARECIP`: one quadratic estimate of `1/a` (or of `e^a`).
    SfpArecip { mod1: u32, a: LReg, d: LReg },
    /// `SFPMUL24`: the low (or, with `upper`, the high) 23 bits of the product
    /// of two 23-bit integers.
    SfpMul24 {
        upper: bool,
        a: LReg,
        b: LReg,
        d: LReg,
    },
    /// `SFPMAD`: `d = a * b + c` in one rounding step. `mod1`'s bit 1 is
    /// "negate the addend" (`a * b - c`), the form the hardware uses for a
    /// bare multiply; a negated *product* is a `SfpMov` in the complement-sign
    /// form, since the instruction has no mode for it.
    SfpMad {
        mod1: u32,
        a: LReg,
        b: LReg,
        c: LReg,
        d: LReg,
    },
    /// `SFPSTOCHRND`: `a` to a small integer, keeping `mod1`'s range, with
    /// `round`'s rounding.
    SfpStochRnd { mod1: u32, a: LReg, d: LReg },
    /// `SFPGT`: compare the lane `vd` against `vc`, writing `-1`/`0` into
    /// `vd` (`mod1` bit 3, `SET_VD`) or setting the lane flags (`mod1` bit 0,
    /// `SET_CC`). `vd` is both an operand and the destination.
    /// `SFPGT`: set the flags (or, with `SET_VD`, write `-1`/`0`) from
    /// `vd > vc`. `fp32` is the instruction's comparison mode: `true` compares
    /// the operands as fp32 values, `false` as two's-complement `int32` (the
    /// mode a raw `-1`/`0` bool is tested in).
    SfpGt {
        mod1: u32,
        fp32: bool,
        vc: LReg,
        vd: LReg,
    },
    /// `SFPLE`: `vd <= vc`, the same two ways.
    /// `SFPLE`: the same for `vd <= vc`.
    SfpLe {
        mod1: u32,
        fp32: bool,
        vc: LReg,
        vd: LReg,
    },
    /// The unpacker's `Config` bank for `unit`.
    UnpackConfig {
        unit: u8,
        to_src: bool,
        dtype: DType,
        haloize: bool,
        /// `UNPn_ADD_DEST_ADDR_CNTR`: the destination address is the context
        /// base *plus* the `ch1` counter (the face `Setadczw`'s `z1` names)
        /// instead of the context base alone.
        add_dest_cntr: bool,
        /// `UNPn_ADDR_CTRL_ZW_REG_1_Zstride`: the byte step the `ch1` counter
        /// adds per destination face.
        ch1_z_stride: u32,
    },
    /// `UNPACR`: the page [`MirOp::QuasarUnpackBase`] names into `unit`'s
    /// configured destination.
    Unpacr {
        unit: u8,
        count: u32,
        flip: bool,
        /// The per-unpack address-counter increments (`UNPACR_Regular`'s
        /// `Ch0ZInc`/`Ch0YInc`/`Ch1ZInc`/`Ch1YInc`, bits 0-1/2-3/4-5/6-7). A
        /// nonzero increment walks the operand's faces across MOP replays
        /// (`llk_unpack_AB_matmul.h:389-427`); zero leaves the counters to
        /// `SETADCZW`.
        addr_mode: u8,
    },
    /// The bare `UNPACR` instruction with no address-counter programming: one
    /// word, for the replay bodies and template slots transcribed verbatim
    /// from tt-metal (`llk_unpack_AB_matmul.h:99`, the MOP's recorded
    /// `TTI_UNPACR`). The counters and the configured bank are the ones the
    /// last `Setadcx`/`Setadczw`/`UnpackConfig` left.
    UnpacrWord {
        unit: u8,
        flip: bool,
        addr_mode: u8,
    },
    /// `UNPACR_NOP` with `SET_DVALID` and `UNP_ZEROSRC`: tt-metal's
    /// `_llk_unpack_set_srcb_dummy_valid_` (`llk_unpack_common.h:339`), which
    /// publishes `unit`'s source bank as valid without reading L1, so the math
    /// thread's `MOVD2B`/`MOVB2A`/`MOVA2D` can wait on a bank no unpack filled.
    /// `unit` is the unpacker: 0 `SrcA`, 1 `SrcB`.
    UnpacrNopSetDvalid { unit: u8 },
    /// `SETADCZW`: which face the unpacker reads next.
    Setadczw {
        u0: bool,
        u1: bool,
        z0: Option<u32>,
        z1: Option<u32>,
        w0: Option<u32>,
        w1: Option<u32>,
    },
    /// `SETADCX`: the element run the unpacker walks.
    Setadcx { unit: u8, first: u32, count: u32 },
    /// `SETADCXX`: the element run the unpacker walks, as the instruction
    /// itself. [`MirOp::Setadcx`] only records the run for the next config
    /// write; this one is for a program that sets the counters once and then
    /// unpacks from a replay (`llk_unpack_AB_matmul_init_`'s
    /// `TT_SETADCXX`, `llk_unpack_AB_matmul.h:270-281`).
    SetadcxWord { unit: u8, first: u32, count: u32 },
    /// `MVMUL`: `Dst` rows starting at `at` accumulate `SrcA * SrcB`.
    Mvmul {
        reg: Dst,
        at: u32,
        addr_mod: u32,
        flip_a: bool,
        flip_b: bool,
        /// The `SrcA` operand reached the bank through the unpacker's
        /// within-face transpose: tt-metal's `matmul_init` `transpose`
        /// (`_llk_unpack_AB_matmul_init_`, which sets
        /// `THCON_SEC0_REG2_Haloize_mode`; `llk_unpack_AB_matmul.h:225,241,261`).
        /// `MVMUL` itself has no transpose operand — the face order and the
        /// unpacker's `Haloize_mode` carry it, so the encoded word is the same —
        /// and this field is the machine IR's record of the transposed product.
        b_transpose: bool,
        /// The `Src` banks this instruction reads: bit 0 `SrcA`, bit 1 `SrcB`,
        /// the encoding `clear_dvalid` uses. The ISA names both banks as
        /// operands; a circular-buffer operation over a bank needs the same name here, or a
        /// reader cannot be told from one that only hands a bank back.
        src_banks: u8,
    },
    /// `ELWADD`/`ELWSUB`/`ELWMUL` over eight `Dst` rows.
    Elw {
        op: ElwOp,
        bcast: Bcast,
        addr_mod: u32,
        /// The `Src` banks this instruction hands back to the unpacker
        /// (`clear_dvalid`: 1 `SrcA`, 2 `SrcB`, 3 both). tt-metal's broadcast
        /// MOP clears `SrcB` after the last instruction of every face and both
        /// after the last face (`llk_math_eltwise_binary_broadcast.h:117-126`).
        clear: u32,
        /// The `Src` banks this instruction reads, in `clear`'s encoding.
        src_banks: u8,
        /// `dest_accum_en`: add this pass into the `Dst` rows instead of
        /// overwriting them, which is how a multiply's fidelity phases add up
        /// (`llk_math_eltwise_binary_broadcast.h:41-45`).
        accum: bool,
        reg: Dst,
        at: u32,
    },
    /// `GAPOOL`: fold one 16x16 face over its rows into the destination row.
    Gapool {
        flip_src_b: bool,
        flip_src_a: bool,
        addr_mod: u32,
        reg: Dst,
        at: u32,
        /// The `Src` banks this instruction reads, in `clear_dvalid`'s encoding.
        src_banks: u8,
    },
    /// `GMPOOL`: the max fold over one 16x16 face's rows.
    Gmpool {
        flip_src_b: bool,
        flip_src_a: bool,
        addr_mod: u32,
        arg_max: u32,
        reg: Dst,
        at: u32,
        /// The `Src` banks this instruction reads, in `clear_dvalid`'s encoding.
        src_banks: u8,
    },
    /// `MOVD2B`: `Dst` into `SrcB`.
    Movd2b {
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        move4_rows: bool,
        /// Quasar's `transpose` bit: write the `Dst` rows into `SrcB` columns.
        /// Blackhole has no such field — it transposes with `TRNSPSRCB` — so
        /// that encoder ignores it.
        transpose: bool,
        reg: Dst,
        at: u32,
    },
    /// `MOVB2D`: `SrcB` into `Dst`.
    Movb2d {
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        /// Eight rows (`MOVB2D`'s `transfer_sz` 2). Quasar's row-reduce copy
        /// uses it; Blackhole's field is one bit (`Move4Rows`), so only Quasar
        /// emits it.
        move8_rows: bool,
        move4_rows: bool,
        reg: Dst,
        at: u32,
    },
    /// `MOVB2A`: `SrcB` rows into `SrcA` rows.
    ///
    /// Nothing emits this since the 32-bit row reduce stopped parking its low
    /// halves in `SrcA`: this silicon's `MOVB2D`/`MOVA2D` with the 32-bit low
    /// operand replaces a whole element rather than merging into its low half, so
    /// the wide arm transposes the high halves only (`lower.rs`). The op stays
    /// for the exact low-half path when that gets a merge of its own.
    #[allow(dead_code)]
    Movb2a {
        src_a_row: u32,
        addr_mod: u32,
        move4_rows: bool,
        src_b_row: u32,
    },
    /// `MOVA2D`: `SrcA` rows into `Dst` rows.
    Mova2d {
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        move8_rows: bool,
        reg: Dst,
        at: u32,
    },
    /// `TRNSPSRCB`: transpose the 16x16 block in `SrcB` rows 16..31 in place.
    Trnspsrcb,
    /// `ZEROSRC`: write zeros (or negative infinity) over the source banks.
    /// `zero_val` is the ISA's `NegativeInfSrcA`, `write_mode` its
    /// `SingleBankMatrixUnit`, `bank_mask` its `BothBanks`, and the last two
    /// are `src_mask`'s two bits. tt-metal's `TTI_ZEROSRC(0, 1, 0, 1)` clears
    /// the current `SrcA` bank.
    Zerosrc {
        zero_val: bool,
        write_mode: bool,
        bank_mask: bool,
        clear_src_b: bool,
        clear_src_a: bool,
    },
    /// `ALU_ACC_CTRL`: the `Dst` width the Matrix Unit and the moves address.
    AluAccCtrl { fp32: bool, zero_flag_src: bool },
    /// `ALU_FORMAT_SPEC_REG0_SrcA`, through the override bit.
    ///
    /// `format` is the ISA's `DataFormat` number: `0` fp32, `4` tf32, `5`
    /// bf16. The transpose switches between them because a 32-bit `Dst` element
    /// is transposed as two 16-bit halves.
    SrcAFormat { format: u32 },
    /// `SETRWC`: the `SrcA`/`SrcB`/`Dst` row counters and the fidelity phase.
    Setrwc {
        src_a: u32,
        src_b: u32,
        dst: u32,
        flip_src_a: bool,
        flip_src_b: bool,
        dst_cr: bool,
    },
    /// `INCRWC`: advance the `SrcA`/`SrcB`/`Dst` row counters. tt-metal reaches
    /// the same state with `SETRWC(CR_B, +8)`, which this IR cannot spell (the
    /// counter values are four-bit, and 16 does not fit); the ISA has the
    /// dedicated increment, and `SrcBVal` is only four bits wide.
    Incrwc { src_a: u32, src_b: u32, dst: u32 },
    /// `fence`: a full memory fence on this RISC core. Needed where a store
    /// must land before a later store reaches another unit — the nine
    /// `MOP_CFG` words before the `MOP` that reads them (`tt-firmware`'s
    /// `load_mop_config` ends with its `publish()`, a bare `fence`).
    Fence,
    /// `RDCFG`: a `ThreadConfig` word into the unpacker's GPR file
    /// (`TTI_RDCFG`, `llk_unpack_AB_matmul.h:76`). `gpr` is a GPR index, not a
    /// RISC-V register (`ckernel_gpr_map.h`).
    RdCfg { gpr: u8, cfg: u16 },
    /// `ADDDMAREG`: `a + b -> d` over the unpacker's GPR file (measured,
    /// `step38_gpr_add`). GPR indices, like [`MirOp::RdCfg`].
    AddDmaReg { d: u8, a: u8, b: u8 },
    /// One whole `SETC16` `ThreadConfig` word (address and value).
    ThreadWord { addr: u16, value: u16 },
    /// Wait until the Matrix Unit has drained.
    WaitMatrix,
    /// tt-metal's transpose predicate
    /// (`llk_math_transpose_dest.h:179`): wait until `SrcA` and `SrcB` are
    /// published to the Matrix Unit, and the `SFPU`/Matrix pipelines before it
    /// have drained. The unpack-to-`Dst` arm has no unpack that fills either
    /// bank, so the dummy `SET_DVALID` publications are asynchronous to the
    /// math thread and the first move must wait for them.
    WaitSrcValid,
    /// The base `Dst` register an unpack writes to.
    Setdst { reg: Dst },
    /// `ZEROACC` with `CLR_ALL`: tt-metal's
    /// `TTI_ZEROACC(p_zeroacc::CLR_ALL, is_fp32_dest_acc_en, 0, ADDR_MOD_1, 0)`
    /// (`_llk_math_clear_dest_section_`, `llk_math_common.h:117-136`;
    /// `_llk_pack_dest_section_done_`, `llk_pack_common.h:61-80`). One
    /// instruction on the Matrix Unit clears the whole bank, where the
    /// row-by-row `SFPSTORE` sweep of an accumulator fill costs 32 words a
    /// tile. Only used when the fill's region is the whole bank.
    ZeroaccAll,
    /// `ZEROACC` with `CLR_HALF`: the same clear on the active half of a
    /// 16-bit `Dst` (`dest_offset_id % 2` is the `where` operand). Only used
    /// when the fill's region is exactly one half; `reg` is the region's first
    /// slot, the half being its slot index over half the bank.
    ZeroaccHalf { reg: Dst },
    /// The Matrix Unit's destination base for a `MOP` run: tt-metal's
    /// `set_dst_write_addr<DstTileShape::Tile32x32, ...>` writes the tile's
    /// register, `tile << 6`, into `DEST_TARGET_REG_CFG_MATH_Offset`
    /// (`cmath_common.h:263-284`, `llk_math_matmul.h:996`). The value is an
    /// address the allocator has to be able to rewrite, so the op names the
    /// `Dst` rather than carrying a number.
    SetDstTarget { reg: Dst },
    /// The packer's L1 destination on Quasar: the page [`MirOp::CbReserve`]
    /// reserved, named as a buffer-descriptor tile index rather than the
    /// Blackhole `SETDMAREG`/`WRCFG` base-address sequence (`lower::push_pack_base`).
    QuasarPackBase {
        cb: Cb,
        /// The page's byte offset from the cb's write pointer, as on
        /// [`MirOp::QuasarUnpackBase`].
        offset: u32,
        /// A run-time page index, already scaled to the interface's units.
        extra: Option<u8>,
    },
    /// The packer's `Config` bank: the fields a pack's formats, edge mask and
    /// L1-accumulate mode decide. `l1_acc` is `Pack_L1_Acc`: the pack adds into
    /// the destination page instead of overwriting it.
    SetPackConfig {
        dtype: DType,
        mask: PackMask,
        l1_acc: bool,
    },
    /// `DEST_TARGET_REG_CFG_PACK_SEC0_Offset`: the `Dst` register and row the
    /// next pack reads its first row from.
    SetPackOffset { reg: Dst, at: u32 },
    /// `PACR` per four `Dst` rows.
    PackRows { rows: u32, last: bool },
    /// The unpacker's L1 source: the page [`MirOp::CbWait`] waited for, at
    /// `offset` bytes past the cb's read pointer, plus `extra` 16-byte units
    /// the RISC-V program computed. The offset names which page of a block this
    /// unpack reads -- tt-metal's `get_tile_l1_byte_address`, `fifo_rd_ptr +
    /// fifo_page_size * tile_index` (`cb_api.h:143-151`), where `tile_index` is
    /// `matmul_tiles`' run-time argument, not a constant.
    QuasarUnpackBase {
        cb: Cb,
        unit: u8,
        offset: u32,
        extra: Option<u8>,
    },
    /// `SETDMAREG`: stage a 32-bit GPR value into the `Config` bank's
    /// `NewValue` half-register pair (`ResultHalfReg`), `high` selecting the
    /// upper 16 bits. The instruction word is built from `value` and pushed
    /// through the instruction FIFO, exactly as tt-metal's `TT_SETDMAREG`.
    SetDmaReg {
        value: u8,
        /// The GPR whose half-word the instruction writes (`ResultHalfReg` is
        /// `target * 2 + high`). The unpacker's replay reads its own GPRs
        /// (`p_gpr_unpack::TILE_SIZE_A`), not the config staging register.
        target: u8,
        high: bool,
    },
    /// `WRCFG`: write the `Config` word `cfg` from GPR `input`.
    Wrcfg { input: u8, cfg: u16 },
    /// `STALLWAIT`: hold `block` until `cond` clears.
    Stallwait { block: u32, cond: u32 },
    #[allow(dead_code)] // Constructed by the matmul MOP lowering (next change).
    /// `MOP`: run the thread's MOP expander. `template` selects the expander
    /// form, `count` is one less than the iteration count, and `mask_lo` is the
    /// low 16 bits of the mask; the high 16 come from [`MirOp::MopCfg`]. The
    /// layout is `WormholeB0/TensixTile/TensixCoprocessor/MOP.md`, confirmed on
    /// Blackhole by `crates/tt-tests/tests/step36_mop.rs`.
    Mop {
        template: u8,
        count: u8,
        mask_lo: u16,
    },
    /// `MOP_CFG`: set the high 16 bits of the MOP expander's mask
    /// (`MOP_CFG.md`).
    #[allow(dead_code)] // Constructed by the matmul MOP lowering (next change).
    MopCfg { mask_hi: u16 },
    /// `REPLAY`: record the `count` instructions that follow into the replay
    /// buffer at `index` (`load`), or execute that range (`exec`). tt-metal's
    /// `lltt::record` and `lltt::replay_insn`, and what a `Mop` template runs.
    Replay {
        index: u16,
        count: u16,
        exec: bool,
        load: bool,
    },
    /// The `STALLWAIT` that drains the unpacker (tt-metal's
    /// `wait_for_unpacker0`, plus `wait_for_unpacker1` for unit 1).
    WaitUnpacker { unit: u8 },
    /// The `STALLWAIT` that drains the packer (`wait_for_packer`).
    WaitPacker,
    /// `NOP`: the non-consumer `WRCFG.md` wants after the write.
    Nop,
    /// `cb_wait_front`: wait for `n` pages to be published on this cb.
    CbWait { cb: Cb, n: u32 },
    /// `cb_pop_front`: release the `n` pages [`MirOp::CbWait`] waited for.
    CbPop { cb: Cb, n: u32 },
    /// `cb_reserve_back`: wait for `n` free pages on this cb.
    CbReserve { cb: Cb, n: u32 },
    /// `cb_push_back`: publish the `n` pages [`MirOp::CbReserve`] reserved.
    CbPush { cb: Cb, n: u32 },
    /// `SEMINIT`: the semaphore's initial `Value` and its `Max`.
    Semset { sem: u8, value: u8 },
    /// `SEMPOST` on this core.
    SemPost { sem: u8 },
    /// tt-metal's `semaphore_post` in `_llk_unpack_AB_matmul_`: a RISC store of
    /// zero to the semaphore's `SemaphoreAccess` word, announcing that a config
    /// context has been handed to the unpacker, not that its work finished
    /// (`llk_unpack_AB_matmul.h:353`, `ckernel.h:268-277`). The matching
    /// [`MirOp::SemGet`] is pushed after the `MOP`; the pair bounds the
    /// contexts in flight.
    SemPostBare { sem: u8 },
    /// A RISC spin on a semaphore: `while semaphore_read(sem) >= bound`
    /// (tt-metal's `wait_for_next_context`, `cunpack_common.h:163-168`). The
    /// read is `SEMAPHORE_ACCESS + 4·sem` in the RISC-V address space
    /// (`tt-isa/src/tensix.rs`, "RISCV access to semaphores"); `T0`, `T1` and
    /// `T2` are the loop's scratch.
    SemPollBelow { sem: u8, bound: u8 },
    /// `SEMWAIT` on this core, holding `before`'s blocks.
    SemWait { sem: u8, before: u8 },
    /// `SEMWAIT` for a non-zero value without the `SEMGET` (tt-metal's
    /// `packer_wait_for_math_done`). The get belongs to the release.
    SemWaitNoGet { sem: u8, before: u8 },
    /// `SEMGET`: decrement a semaphore without waiting (tt-metal's
    /// `pack_dest_section_done`).
    SemGet { sem: u8 },
    /// `SEMWAIT` C1: hold this thread's blocks until `sem`'s value is below
    /// its maximum.
    SemWaitFree { sem: u8 },
    /// `CoprocessorDoneCheck`: `store_blocking(&pc_buf_base[1], 0)` — a store
    /// to `PC_BUF_BASE + 4`, a load of the same word and an instruction that
    /// consumes the load, which holds this RISC until the Tensix coprocessor
    /// has finished every instruction this thread pushed
    /// (`BabyRISCV/ManualTTSync.md`, "`CoprocessorDoneCheck`";
    /// `ckernel.h::tensix_sync`). A RISC store cannot be ordered after the
    /// engine any other way: `STALLWAIT` holds back later Tensix instructions,
    /// not a RISC store (`cpack_common.h:615-618`).
    TensixSync,
    /// `MOPExpanderDoneCheck`: `store_blocking(&pc_buf_base[2], 0)`, the RISC
    /// store that blocks until this thread's MOP expander is idle. tt-metal's
    /// `ckernel_template::program` opens with it, so a template may be
    /// reprogrammed while an earlier `MOP` is still expanding
    /// (`ckernel_template.h:393`; `ckernel.h:238-241`).
    MopSync,
    /// The producer's post on an L1-semaphore edge: store 1 to the word at
    /// `at`. It follows a [`MirOp::TensixSync`], so the data it announces has
    /// finished in the engine.
    L1Post { at: u32 },
    /// The producer's back-pressure on an L1-semaphore edge: `fence`, `lw`, and
    /// branch back while the word at `at` is not zero. The fence is the L0
    /// invalidation every L1 poll needs (`MemoryOrdering.md:57-60`,
    /// `dataflow_api.h:2114-2125`).
    L1WaitFree { at: u32 },
    /// The consumer's take on an L1-semaphore edge: `fence`, `lw`, branch back
    /// while the word at `at` is zero, then store zero. The take happens before
    /// the consumer's next access, exactly where `SEMWAIT`+`SEMGET` sat.
    L1Wait { at: u32 },
    /// The next `len` ops form one row body run `count` times.
    Repeat { len: u16, count: u16 },
    /// Start of a loop: the ops up to the matching [`MirOp::EndLoop`] run
    /// `count` times.
    Loop { count: u32 },
    /// Start of a loop whose trip count is already in `reg`.
    LoopReg { reg: u8 },
    /// `reg = value`.
    Li { reg: u8, value: u32 },
    /// `reg = *(a0 + arg)`: a launch argument word.
    LoadArg { reg: u8, arg: i32 },
    /// `reg = *(base + at)`: a word read out of L1. The movers read a cb's
    /// page pointer out of the CB table and a program value out of a page.
    Lw { reg: u8, base: u8, at: i32 },
    /// `*(base + at) = value`: a word stored to L1 — one of the NoC initiator
    /// registers, or a value the program asked for.
    Sw { value: u8, base: u8, at: i32 },
    /// `bne a, b, imm`: branch by `imm` bytes when the two registers differ.
    /// This is the hardware instruction, so a spin is written as the two
    /// instructions it is — a `Lw` and a `Bne` back to it — rather than as a
    /// macro op that fixes its own base register. A spin has no trip count, so
    /// it is not a [`MirOp::Loop`].
    Bne { a: u8, b: u8, imm: i32 },
    /// The mover's read barrier, tt-metal's `noc_async_read_barrier`
    /// (`ncrisc_noc_reads_flushed`): poll this NIU's read-response counter until
    /// it equals the number of reads the program has issued, which `issued`
    /// holds. The counter is cumulative from reset and `issued` is seeded from
    /// it at the program's start (`noc_local_state_init`), so neither the
    /// simulator's zero nor another launch's leftover can satisfy or block it.
    NiuReadsFlushed { received: i32, issued: u8 },
    /// The mover's write barrier. It completes on either of the two counters
    /// the NIU offers for a response-marked write: the cumulative
    /// `WR_ACK_RECEIVED` reaching the software count `issued` (tt-metal's
    /// `noc_async_write_barrier`), or the per-ID completion level being seen
    /// non-zero and then draining to zero (the level
    /// `firmware/src/lib.rs::drain` waits on for the same NC writes). The first
    /// is exact while the NIU advances it; the second is the counter this
    /// silicon does acknowledge these writes in. Either one closing releases
    /// the page; the level's zero before its issue is why it is seen non-zero
    /// first.
    NiuWritesFlushed {
        acked: i32,
        issued: u8,
        outstanding: i32,
    },
    /// `ADDI reg, reg, 1`: tt-metal's `noc_reads_num_issued[noc] += 1` /
    /// `noc_nonposted_writes_acked[noc] += 1`.
    Increment { reg: u8 },
    /// `addi d, s, imm`: the hardware's 12-bit immediate add. A mover uses it
    /// to bias its NIU base onto another command buffer and back, which costs
    /// no register.
    Addi { d: u8, s: u8, imm: i32 },
    /// `tt.rocc.cmdbuf_wr_reg`: write `value` into command-buffer `buffer`'s
    /// register `register` (`tt_rocc_accel_reg.h` indices, the low six bits of
    /// the RoCC `funct7`). A Quasar mover programs an overlay command buffer
    /// this way; there is no memory-mapped initiator block to store into.
    CmdbufWrReg { buffer: u8, register: u8, value: u8 },
    /// `tt.rocc.cmdbuf_issue_trans`: fire the transaction staged in `buffer`.
    CmdbufIssue { buffer: u8 },
    /// The overlay's completion counter, then a spin until it reads zero:
    /// `tt.rocc.scmdbuf_wr_sent` (a write's data has left L1) or
    /// `tt.rocc.scmdbuf_tr_ack` (every issued transaction is acknowledged) into
    /// `reg`, then `bne reg, zero` back to the read.
    RoccPoll { write: bool, reg: u8 },
    /// Wait until the word at `(base)` is non-zero: `fence`, `lw`, then branch
    /// back, leaving the value in `reg`. `base` holds the address, because a
    /// collective's words live at a launch-staged address rather than a fixed
    /// one. The fence is tt-metal's `invalidate_l1_cache` in
    /// `noc_semaphore_wait` (`dataflow_api.h:2114-2125`); a NoC write into L1
    /// can be shadowed by the core's L0 cache otherwise.
    L1PollNonZero { base: u8, reg: u8 },
    /// Wait until the word at `(base)` is at least `bound`, leaving the value
    /// in `reg`. This is the sender's credit wait, and it is a `>=` rather than
    /// an equality so the counter is never re-armed: credits accumulate, and a
    /// sender that has run ahead of them simply waits.
    L1PollBelow { base: u8, reg: u8, bound: u8 },
    /// Run the ops up to the matching [`MirOp::EndIf`] when `cond` is non-zero.
    /// A two-word long branch (`bne` over a `jal`, as [`MirOp::Loop`] opens):
    /// a body may carry a whole multicast request.
    IfNonZero { cond: u8 },
    /// The end of an [`MirOp::IfNonZero`] body.
    EndIf,
    /// `reg = core_info[axis]`: this core's logical grid coordinate.
    LoadCoord { reg: u8, axis: u8 },
    /// `d = a op b`, in RISC-V.
    IArith { op: IOp, d: u8, a: u8, b: u8 },
    /// `d = cond != 0 ? a : b`, in RISC-V. The ISA has no conditional move
    /// (no Zicond), so this is the branch form:
    /// `bne cond, zero, +12; addi d, b, 0; jal zero, +8; addi d, a, 0` — four
    /// words, which also keeps working when `d` aliases `a` or `b`.
    Cmov { cond: u8, a: u8, b: u8, d: u8 },
    /// The branch back to the matching [`MirOp::Loop`] or [`MirOp::LoopReg`].
    EndLoop,
}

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
/// The chip a machine kernel is lowered for. It selects the movers' NoC
/// request sequence; the datapath programs are the same on both.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum Target {
    #[default]
    Blackhole,
    Quasar,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MachineKernel {
    /// Every op, in the order the lowering met it, with the core it runs on.
    pub ops: Vec<(Core, MirOp)>,
    /// The chip this machine kernel is lowered for. Only the movers differ: a
    /// Blackhole mover stores its NoC request into the initiator's register
    /// block, a Quasar mover stages it in a RoCC command buffer. Everything
    /// above that — the cbs, the arguments, the address arithmetic — is the
    /// same program on both.
    pub target: Target,
    /// The circular buffers the ops name.
    pub cbs: Slab<Cb, CbInfo>,
    /// The `Dst` registers the ops name.
    pub dsts: Slab<Dst, DstInfo>,
    /// The `Dst` sections the lowering minted: a block value's `m * n` tiles,
    /// handed over by math and pack as one unit. tt-metal's `tile_regs_acquire`
    /// and `tile_regs_commit` bracket the whole section's math and
    /// `tile_regs_wait`/`tile_regs_release` its whole pack
    /// (`bmm_large_block_zm.cpp:55-110`), so [`crate::optimize::reg_sync`] syncs
    /// per section rather than per tile. Every register not named here is a
    /// section of its own.
    ///
    /// The section ids are names until [`MachineKernel::alloc`] gives them
    /// physical places: `alloc` rewrites them to the slots the block's tiles
    /// were assigned (a tile with several definitions contributes every slot),
    /// and `reg_sync` then reads the physical sections.
    pub sections: Vec<Vec<Dst>>,
    /// The lane registers the ops name.
    pub lregs: Slab<LReg, DType>,
    /// Is the `Dst` bank in 16-bit mode? One mode for the whole kernel.
    pub dst_is_16_bit: bool,
    /// The semaphore table, in index order: `(index, initial value)`.
    pub sems: Vec<(u8, u8)>,
    /// Byte address of the L1-semaphore l1_semaphore's words, placed by
    /// [`MachineKernel::plan_cbs`] at the end of the cb arena. Zero when the
    /// arena was planned before a l1_semaphore was needed.
    pub l1_sem_base: u32,
    /// How many l1_semaphore words [`crate::optimize::reg_sync`] handed to the
    /// l1_semaphore. The setup program seeds this many words at every launch.
    pub l1_sem_count: u8,
    /// The initial value of each l1_semaphore word, in index order. A word starts at
    /// one when its edge's first take precedes its first post (the take
    /// releases the epoch before the body's first write); every other word
    /// starts free at zero.
    pub l1_sem_init: Vec<u8>,
    /// The multicast sites, in the order the lowering assigned them. Their
    /// addresses are placed by [`MachineKernel::plan_cbs`].
    pub mcast: Vec<McastSite>,
    /// Byte address of the coordinate table: one word per logical `(x, y)`,
    /// holding the packed NoC coordinate a request names. Placed by
    /// [`MachineKernel::plan_cbs`] and staged by the runtime, because the
    /// logical grid is not the physical one on a harvested chip and a rectangle
    /// has to be named in physical coordinates.
    pub coords: u32,
    /// The launch grid, taken from the program's `grid` op.
    pub grid: [crate::module::GridTerm; 2],
    /// Where the host stages this core's logical grid coordinate; the two
    /// chips' launches put it in different words ([`CORE_INFO`]).
    pub core_info: u32,
    /// One launch argument per parameter, in program order.
    pub params: Vec<crate::module::ParamKind>,
}

impl MachineKernel {
    /// Append `op` to `core`'s program.
    pub fn push(&mut self, core: Core, op: MirOp) {
        self.ops.push((core, op));
    }

    /// One core's program, in program order. The semaphore inits are not
    /// instructions and have no program of their own, so they are not here.
    pub fn stream(&self, core: Core) -> impl Iterator<Item = MirOp> + '_ {
        self.ops
            .iter()
            .filter(move |(c, op)| *c == core && !matches!(op, MirOp::Semset { .. }))
            .map(|(_, op)| *op)
    }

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
        for (id, dtype) in self.lregs.iter() {
            writeln!(f, "lreg{} = lane {}", id.0, dtype.name())?;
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
        for (core, op) in self.ops.iter() {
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
    for (position, (core, op)) in m.ops.iter().enumerate() {
        let slot = cores.iter().position(|c| c == core).unwrap_or(0);
        if matches!(op, MirOp::Semset { .. }) {
            semsets[slot] += 1;
            continue;
        }
        let id = nodes.len();
        let index = streams[slot].len() + semsets[slot];
        nodes.push((*core, index, *op, position));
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
