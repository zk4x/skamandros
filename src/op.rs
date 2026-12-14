// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The kernel's single op set: the virtual variants are the text
//! program's, and the first pass (lowering) removes them; the machine
//! variants are what the roles execute. Both share one enum, so a pass
//! that writes a machine op where a virtual one stood needs no second
//! type to carry it. `OpLinked::kind` in `crate::kernel` says which
//! phase an op is in: a virtual one is a program the lowering has not
//! reached, a machine one is what a role runs.

use crate::dtype::{BOp, UOp};
use crate::dtype::{DType, Dim, Span, span_operands};
use crate::kernel::{CbId, DstId, LRegId, OpId, ShapeId};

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

/// One operation of the kernel: a machine variant or a virtual one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    // ---- machine half: what the roles execute ----
    /// `SFPLOAD`: `Dst` row into a lane register.
    Sfpload {
        lreg: LRegId,
        reg: DstId,
        at: u32,
        dtype: DType,
    },
    /// `SFPSTORE`: lane register into a `Dst` row.
    Sfpstore {
        lreg: LRegId,
        reg: DstId,
        at: u32,
        dtype: DType,
    },
    /// `SFPLOADI` twice: the two halves of `bits` into every lane of `lreg`.
    LaneConst { lreg: LRegId, bits: u32 },
    /// One unary SFPU instruction; the operand is a lane register.
    UnarySfp {
        op: UnarySfpOp,
        a: LRegId,
        d: LRegId,
    },
    /// One binary SFPU instruction; both operands are lane registers.
    BinarySfp {
        op: BinarySfpOp,
        a: LRegId,
        b: LRegId,
        d: LRegId,
    },
    /// `SFPMOV`: one lane into another, unchanged.
    SfpMov { a: LRegId, d: LRegId },
    /// `SFPABS`: the magnitude of `a`. `mod1` 0 negates a two's complement
    /// word (and leaves `INT_MIN` alone), 1 clears the sign bit of an FP32.
    SfpAbs { mod1: u32, a: LRegId, d: LRegId },
    /// `SFPCAST`: one conversion mode, lanewise. `mod1` 0 is
    /// `INT32_TO_FP32_RNE`, 2 `SM32_TO_INT32`, 3 `INT32_TO_SM32`.
    SfpCast { mod1: u32, a: LRegId, d: LRegId },
    /// `SFPEXEXP`: `a`'s exponent field, as an integer. `mod1` is the
    /// instruction's mode word: bit 3 is the "no debias" bit and bits 1:0 pick
    /// the condition-code source (2 is "sign/complement").
    SfpExexp { mod1: u32, a: LRegId, d: LRegId },
    /// `SFPEXMAN`: `a`'s mantissa field, as an integer. `mod1` 1 (`PAD9`) is
    /// the fraction alone; 0 puts the implicit one in bit 23.
    SfpExman { mod1: u32, a: LRegId, d: LRegId },
    /// `SFPIADD`: `d = a + imm` (or `a + VC` when `mod1`'s argument bit is
    /// clear), with `a` in the instruction's `VC` slot. Modifier 4 is
    /// "leave the lane flags alone", 2 the two's-complement `VC - VD` form.
    SfpIadd {
        imm: u32,
        a: LRegId,
        d: LRegId,
        mod1: u32,
    },
    /// `SFPSHFT`: `d = a` shifted by the amount in `amount`'s lane. `mod1` 2
    /// is the arithmetic (sign-extending) right shift; without it the shift is
    /// logical.
    SfpShft {
        mod1: u32,
        amount: LRegId,
        a: LRegId,
        d: LRegId,
    },
    /// `SFPSETCC`: set the lane condition mask from `a`. It writes no lane, so
    /// the op has no destination: `VD` is only the backdoor-load gate, and the
    /// encoder passes 0 there.
    SfpSetcc { mod1: u32, a: LRegId },
    /// `SFPENCC`: enable, disable or reset the lane condition mask. Bit 0 of
    /// `first` sets it, bit 1 resets every lane's flag.
    SfpEncc { first: u32, second: u32, mod1: u32 },
    /// `SFPARECIP`: one quadratic estimate of `1/a` (or of `e^a`).
    SfpArecip { mod1: u32, a: LRegId, d: LRegId },
    /// `SFPMUL24`: the low (or, with `upper`, the high) 23 bits of the product
    /// of two 23-bit integers.
    SfpMul24 {
        upper: bool,
        a: LRegId,
        b: LRegId,
        d: LRegId,
    },
    /// `SFPMAD`: `d = a * b + c` in one rounding step. `mod1`'s bit 1 is
    /// "negate the addend" (`a * b - c`), the form the hardware uses for a
    /// bare multiply; a negated *product* is a `SfpMov` in the complement-sign
    /// form, since the instruction has no mode for it.
    SfpMad {
        mod1: u32,
        a: LRegId,
        b: LRegId,
        c: LRegId,
        d: LRegId,
    },
    /// `SFPSTOCHRND`: `a` to a small integer, keeping `mod1`'s range, with
    /// `round`'s rounding.
    SfpStochRnd { mod1: u32, a: LRegId, d: LRegId },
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
        vc: LRegId,
        vd: LRegId,
    },
    /// `SFPLE`: `vd <= vc`, the same two ways.
    /// `SFPLE`: the same for `vd <= vc`.
    SfpLe {
        mod1: u32,
        fp32: bool,
        vc: LRegId,
        vd: LRegId,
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
    /// `UNPACR`: the page [`Op::QuasarUnpackBase`] names into `unit`'s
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
    UnpacrWord { unit: u8, flip: bool, addr_mode: u8 },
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
    /// itself. [`Op::Setadcx`] only records the run for the next config
    /// write; this one is for a program that sets the counters once and then
    /// unpacks from a replay (`llk_unpack_AB_matmul_init_`'s
    /// `TT_SETADCXX`, `llk_unpack_AB_matmul.h:270-281`).
    SetadcxWord { unit: u8, first: u32, count: u32 },
    /// `MVMUL`: `Dst` rows starting at `at` accumulate `SrcA * SrcB`.
    Mvmul {
        reg: DstId,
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
        reg: DstId,
        at: u32,
    },
    /// `GAPOOL`: fold one 16x16 face over its rows into the destination row.
    Gapool {
        flip_src_b: bool,
        flip_src_a: bool,
        addr_mod: u32,
        reg: DstId,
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
        reg: DstId,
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
        reg: DstId,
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
        reg: DstId,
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
        reg: DstId,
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
    /// `step38_gpr_add`). GPR indices, like [`Op::RdCfg`].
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
    Setdst { reg: DstId },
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
    ZeroaccHalf { reg: DstId },
    /// The Matrix Unit's destination base for a `MOP` run: tt-metal's
    /// `set_dst_write_addr<DstTileShape::Tile32x32, ...>` writes the tile's
    /// register, `tile << 6`, into `DEST_TARGET_REG_CFG_MATH_Offset`
    /// (`cmath_common.h:263-284`, `llk_math_matmul.h:996`). The value is an
    /// address the allocator has to be able to rewrite, so the op names the
    /// `Dst` rather than carrying a number.
    SetDstTarget { reg: DstId },
    /// The packer's L1 destination on Quasar: the page [`Op::CbReserve`]
    /// reserved, named as a buffer-descriptor tile index rather than the
    /// Blackhole `SETDMAREG`/`WRCFG` base-address sequence (`lower::push_pack_base`).
    QuasarPackBase {
        cb: CbId,
        /// The page's byte offset from the cb's write pointer, as on
        /// [`Op::QuasarUnpackBase`].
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
    SetPackOffset { reg: DstId, at: u32 },
    /// `PACR` per four `Dst` rows.
    PackRows { rows: u32, last: bool },
    /// The unpacker's L1 source: the page [`Op::CbWait`] waited for, at
    /// `offset` bytes past the cb's read pointer, plus `extra` 16-byte units
    /// the RISC-V program computed. The offset names which page of a block this
    /// unpack reads -- tt-metal's `get_tile_l1_byte_address`, `fifo_rd_ptr +
    /// fifo_page_size * tile_index` (`cb_api.h:143-151`), where `tile_index` is
    /// `matmul_tiles`' run-time argument, not a constant.
    QuasarUnpackBase {
        cb: CbId,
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
    /// low 16 bits of the mask; the high 16 come from [`Op::MopCfg`]. The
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
    CbWait { cb: CbId, n: u32 },
    /// `cb_pop_front`: release the `n` pages [`Op::CbWait`] waited for.
    CbPop { cb: CbId, n: u32 },
    /// `cb_reserve_back`: wait for `n` free pages on this cb.
    CbReserve { cb: CbId, n: u32 },
    /// `cb_push_back`: publish the `n` pages [`Op::CbReserve`] reserved.
    CbPush { cb: CbId, n: u32 },
    /// `SEMINIT`: the semaphore's initial `Value` and its `Max`.
    Semset { sem: u8, value: u8 },
    /// `SEMPOST` on this core.
    SemPost { sem: u8 },
    /// tt-metal's `semaphore_post` in `_llk_unpack_AB_matmul_`: a RISC store of
    /// zero to the semaphore's `SemaphoreAccess` word, announcing that a config
    /// context has been handed to the unpacker, not that its work finished
    /// (`llk_unpack_AB_matmul.h:353`, `ckernel.h:268-277`). The matching
    /// [`Op::SemGet`] is pushed after the `MOP`; the pair bounds the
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
    /// `at`. It follows a [`Op::TensixSync`], so the data it announces has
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
    /// Start of a loop: the ops up to the matching [`Op::EndLoop`] run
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
    /// it is not a [`Op::Loop`].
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
    /// Run the ops up to the matching [`Op::EndIf`] when `cond` is non-zero.
    /// A two-word long branch (`bne` over a `jal`, as [`Op::Loop`] opens):
    /// a body may carry a whole multicast request.
    IfNonZero { cond: u8 },
    /// The end of an [`Op::IfNonZero`] body.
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
    /// The branch back to the matching [`Op::Loop`] or [`Op::LoopReg`].
    EndLoop,

    // ---- virtual half: the text program's, removed by the lowering ----
    /// A literal. `bits` holds the two's-complement `i32` or the `f32` bits.
    /// Its shape is the empty one: a literal is a scalar.
    Const { dtype: DType, bits: u32 },
    /// A shape: its members are the term values, in dimension order. A term is
    /// any value of the index dtype, so a shape may be symbolic; an extent that
    /// is fixed (a tile, a cb page) is a `[Dim; 2]` on the op that owns it.
    Shape(ShapeId),
    /// A tensor parameter in DRAM, with its logical shape.
    /// A tensor parameter: `shape` is its element count, which the caller's
    /// DRAM buffer holds. Where the pages live is the launch's business: a
    /// page is named by its index, and the launch hands the mover the DRAM
    /// bank table that index resolves through (tt-metal's tensor accessor).
    /// `mutable` is the text form's `param_mut` declaration; the body's writes
    /// are what [`crate::compile::written_params`] derives, not this flag.
    Param {
        dtype: DType,
        shape: OpId,
        mutable: bool,
    },
    /// A scalar parameter: one word in DRAM, the value a launch argument
    /// carries (the shape `0` in the text form). Its shape is the empty one.
    Variable { dtype: DType },
    /// A CB cb in L1: a page shape and the number of pages. Its CB id is its
    /// own `OpId`; the machine side names the cb by [`crate::kernel::Cb`].
    Cb {
        dtype: DType,
        /// One page's shape: a tile, a row or a column.
        page: [Dim; 2],
        /// Pages in the cb.
        len: Dim,
    },
    /// A named accumulator: one `Dst` region that `matmul`, `sum`/`max` and
    /// `store_to` write, read back by `store_to` into a buffer. It is mutable —
    /// the whole point of it is that a K loop adds into the same rows, and a
    /// reduce's fold accumulates — and it starts unspecified: a program that
    /// needs zeros stores them (`store_to %acc from %zero`). Its shape is which
    /// part of the region the program means, and for a reduce it is the fold:
    /// `1,32`, `32,1` or `1,1`, while `32,32` is `matmul`'s.
    Acc { dtype: DType, shape: [Dim; 2] },
    /// The launch grid, as two terms: Tensix cores are a 2-D grid.
    Grid { x: OpId, y: OpId },
    /// `%i = loop %bound`: the text program's loop, before the lowering gives
    /// it a trip count.
    VirtLoop {
        bound: OpId,
        /// `loop ... unroll`: the body is written out at compile time, once per
        /// trip, with the induction variable folded to a constant. A program
        /// says the shape; the walks with constant page indices are the
        /// compiler's to spell.
        unroll: bool,
    },
    /// `endloop`: closes the innermost open [`Op::VirtLoop`].
    VirtEndLoop,
    /// The end of the reader's segment: the ops before it run on the inbound
    /// mover, and those after the last marker on the writer.
    EndReader,
    /// The end of the compute segments (unpack, math, pack).
    EndCompute,
    /// `%x = grid.x` / `%y = grid.y`: this core's logical coordinate on axis 0
    /// (x) or 1 (y), written by the host before the launch.
    GridCoord { axis: u8 },
    /// DRAM into L1, or L1 into DRAM: exactly one side is a parameter, the other
    /// a buffer. Each side has its own element offset, because a circular buffer
    /// names its page by the cb pointer while the parameter names the access's
    /// own index (zyx's `Op::Copy` carries `src_idx`/`dst_idx`). `shape` is the
    /// unit one base moves: `32,32` a tile, `1,32` a row, `32,1` a column, `1,1`
    /// one element. A copy's unit has to be a whole NoC request, so it is a tile
    /// or a row and nothing narrower. A vector index on the parameter side names
    /// one base per element, and the lanes fill the buffer's page: a `1,32` copy
    /// with 32 bases is 32 rows, one `32,32` page.
    Copy {
        dst: OpId,
        src: OpId,
        dst_offset: OpId,
        src_offset: OpId,
        shape: [Dim; 2],
        /// Which cores issue the request: `in [.., ..]` is every core, the
        /// default when the clause is absent. A narrower span is how a program
        /// says that only the group's leaders read the parameter, so the rest of
        /// the group gets the page from an `expand` instead of from DRAM. The
        /// lowering never infers this: a copy the program wrote for every core
        /// reads on every core.
        span: Span,
    },
    /// `expand %a [8] [4] <.., ..> from <0, ..>`: every core in the span ends
    /// with pages 8..12, the ones the `from` cores hold, the pick cores being
    /// the group's leaders.
    ///
    /// The rule is `torch.expand`'s: per axis the pick is either one coordinate
    /// (`5, 6`) or `..`, meaning "the coordinate this receiver already has".
    /// So `pick` is `..` on every axis where it is *not* narrower than `span`,
    /// and a coordinate where it is. The group is partitioned among the pick
    /// cells along the axes where `pick` is narrower, and each pick cell
    /// multicasts to its part of `span`: one NoC request per pick cell, and the
    /// routers replicate it.
    ///
    /// The source is the same buffer on the pick cores — the program's L1
    /// layout is identical everywhere, and a multicast's one address field is
    /// the sender's own page. `pick` must lie in `span` (the leader is a member
    /// of its group), and it must be narrower than `span` on at least one axis
    /// (else the op is an identity).
    ///
    /// `offset` is the first page sent and `pages` how many: `expand %ba [8]
    /// [4] <.., ..> from <0, ..>` fans out pages 8..12. The index is a page of
    /// the buffer, the same unit `load`/`store`/`copy` name, so a block that
    /// reserves its pages in one go is written and sent at `offset` and lands at
    /// the same page on every receiver — the address is tt-metal's
    /// `cb.get_write_ptr()`, which is why a ring deeper than one block needs the
    /// index named rather than assumed zero (`reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:311,407`).
    ///
    /// Both sides are the same buffer, so no destination is named; a fan-out
    /// that has to land in a different buffer aliases it first.
    Expand {
        src: OpId,
        offset: OpId,
        pages: OpId,
        span: Span,
        from: Span,
    },
    /// `expand_pull`: the receiver-pull analog of `expand`. Same shape —
    /// the same buffer, page index, page count, span and leader pick — but the
    /// page moves by the receivers reading it out of the leaders' L1 instead of
    /// the leaders multicasting it into the receivers'. The leaders still
    /// multicast the 4-byte arrival flag, and the credit protocol is
    /// unchanged: only the page-sized multicast becomes receiver-side
    /// unicast reads.
    ExpandPull {
        src: OpId,
        offset: OpId,
        pages: OpId,
        span: Span,
        from: Span,
    },
    /// `roll %a <span> by [dx, dy]`: the page each core in `span` holds moves
    /// to `core + (dx, dy)`. One unicast per cell.
    ///
    /// `Whole` on an axis is a cb — the page leaving the far end arrives at
    /// the near one — and a bounded span drops what leaves it, which is how a
    /// chain is written. The shift is the sender's: "my page lands at
    /// `mine + v`, not "I take from `mine - v`.
    ///
    /// The destination is the same buffer name at the same page, so it is not
    /// named. The source page is the buffer's read pointer and the destination
    /// page its write pointer: they coincide for a one-page cb and differ by
    /// the cb depth when a pipeline forwards a page it received while
    /// receiving the next one.
    Roll {
        src: OpId,
        span: Span,
        by: [OpId; 2],
    },
    /// L1 buffer into a register value. `shape` is the unit the index's base
    /// names; the result has that shape. The offset counts units of that shape
    /// — a page for a tile, a row for `1,32`, a column for `32,1`, an element for
    /// `1,1` — so a narrow access names one unit of a tiled page without a
    /// second index.
    /// `load` into a fresh register, or into an accumulator when `into` is
    /// set: `load 32,32 %acc = %interm [p]` is tt-metal's `copy_tile` — the
    /// page is unpacked into the accumulator's `Dst` rows, so the Matrix
    /// Unit's next `matmul` accumulates onto the running total a previous
    /// k-block left in L1 (`bmm_large_block_zm.cpp:56-68`). The page is a
    /// value's worth of `Dst`, exactly as a fresh load's is.
    Load {
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
        /// The accumulator the page seeds, when it is not a fresh value.
        into: Option<OpId>,
    },
    /// A register value into an L1 buffer. The offset counts units of `shape`,
    /// as in [`Op::Load`].
    Store {
        src: OpId,
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
        /// `+=`: the packer adds the value into the page already in L1 instead
        /// of overwriting it, tt-metal's `packer_l1_acc`
        /// (`llk_pack_common.h:225-231`). The page is added in the buffer's
        /// dtype, once per pack; the program must have written it first.
        add: bool,
    },
    /// Fill every element of `cb`'s next page with `value`, a scalar constant of
    /// the page's dtype: `fill %ones = %one`.
    ///
    /// The compiler owns a few pages whose contents it makes rather than reads:
    /// a `max` needs a `SrcB` row of exactly 1.0 and names no scaler, so one
    /// page of ones is packed once at the start of the kernel and re-read by
    /// every reduce. This is that page's write, in the IR, so that its
    /// `reserve`/`push` and the consumers' `wait` are placed by
    /// [`crate::sync_cbs`] like every other page's.
    FillCb {
        cb: OpId,
        /// A scalar `Op::Const` in the page's dtype; the page's shape is the
        /// `cb`'s.
        value: OpId,
    },
    /// The only conversion.
    Cast { dtype: DType, src: OpId },
    /// The same bits under another name, between dtypes of equal width.
    Bitcast { dtype: DType, src: OpId },
    /// A 32x32 tile's transpose: `%y = transpose %x`. Element `(r, c)` of the
    /// result is element `(c, r)` of the source, in the same page layout, and the
    /// dtype is unchanged.
    Transpose { src: OpId },
    /// One unary register op.
    Unary { op: UOp, a: OpId },
    /// One binary register op, with implicit broadcast.
    Binary { op: BOp, a: OpId, b: OpId },
    /// An elementwise `max`/`min` written back into an accumulator:
    /// `%acc = maximum %acc %x` (tt-metal's `binary_max_tile(reg, prev, reg)`,
    /// `compute_common.hpp:255-303`). It has no result value: the accumulator's
    /// own `Dst` segment is written, so its liveness extends across a loop.
    AccBinary { op: BOp, acc: OpId, x: OpId },
    /// Branchless select: `cond ? if_true : if_false`. `cond` is a `bool`; the
    /// two values have the same dtype and the result has their shape.
    Select {
        cond: OpId,
        if_true: OpId,
        if_false: OpId,
    },
    /// `a x b` accumulating into a named accumulator. The operands are
    /// `SrcA`/`SrcB` tiles, multiplied and summed over the K faces into `acc`,
    /// which the op adds to rather than replaces: a K loop is one `matmul` under
    /// one `loop`, and two products in a row are two `matmul`s on one `acc`.
    /// The accumulator's dtype is the `acc`'s, so this op names no dtype.
    ///
    /// `b_transpose` is the hardware's in1 transpose (tt-metal's
    /// `matmul_init`/`_llk_unpack_AB_matmul_init_` `transpose`, which sets
    /// `THCON_SEC0_REG2_Haloize_mode` and transposes each 16x16 face of the
    /// `SrcA` operand as it is unpacked): the page named by `b` is the K x N
    /// page the plain form reads, but the product is `a x b^T`.
    ///
    /// **It is the compiler's, not the language's**: the parser always builds
    /// the plain form, and `fuse_matmul_transpose` is what sets this on a
    /// `transpose` that only a `matmul` reads. The printer names the fused op
    /// so a dump shows it (`matmulT`), but a program that writes that word is
    /// not parseable — the way a dump is not always a program. There is no
    /// matching field for `a`: the unpacker has no SrcB transpose (tt-metal's
    /// `transpose` reaches in1 only), so a transposed first operand stays
    /// materialised.
    Matmul {
        acc: OpId,
        a: OpId,
        b: OpId,
        b_transpose: bool,
    },
    /// `sum %acc %x %s`: fold `x` with an add, into `acc`, scaled by the factors
    /// in `s` (tt-metal's `PoolType::SUM`).
    ///
    /// The accumulator's shape picks the axis and the result's home: `1,32`
    /// folds the rows of each column into row 0 (tt-metal's `ReduceDim::Col`),
    /// `32,1` folds the columns of each row into column 0 (`ReduceDim::Row`,
    /// zyx's `TileDim` under the same names), and `1,1` folds the whole tile
    /// into face 0's `[0,0]`. `x` and `s` are `load` pages, because the folding
    /// happens on the Src path: `Row` is the Matrix Unit's `x @ s` (tt-metal's
    /// split — `SUM` with `ReduceDim::ROW` is a matmul against the scaler's
    /// column of ones), and `Col`/`Scalar` are `GAPOOL`, whose scaler is its
    /// `SrcB` operand. The scaler's layout follows the hardware: column 0 for
    /// `Row`, row 0 otherwise.
    Sum { acc: OpId, x: OpId, s: OpId },
    /// `max %acc %x %s`: fold `x` with a maximum into `acc` (tt-metal's
    /// `PoolType::MAX`, `GMPOOL`). The accumulator's shape picks the axis, as
    /// it does for `sum`.
    ///
    /// `GMPOOL` applies only the exponent of a non-unity scaler
    /// (`exp2(floor(log2(|s|)))`), so tt-metal reduces `MAX` with 1.0 and scales
    /// the packed result afterwards. The scaler is still a `SrcB` operand, and
    /// it is named here like `sum`'s: the parser mints the compiler's page of
    /// ones for the two-operand spelling, so every `max` in a program is a page
    /// whose `fill`, `wait` and `push` the IR carries and [`crate::sync_cbs`]
    /// places.
    Max { acc: OpId, x: OpId, s: OpId },
    /// `wait %cb`: the unpacker waits for a published page of the cb.
    Wait { cb: OpId, n: Dim },
    /// `reserve %cb`: the packer takes a free page of the cb.
    Reserve { cb: OpId, n: Dim },
    /// `push %cb`: the page just filled is published.
    Push { cb: OpId, n: Dim },
    /// `pop %cb`: the page just consumed is released.
    Pop { cb: OpId, n: Dim },
    /// The four below are the compiler's, not the language's: `lock_dst` places
    /// them on the `Dst` sections it finds, the printer names them in a dump,
    /// and the parser has no word for any of them. A program that wrote one
    /// would be describing another program's `Dst` semaphores.
    ///
    /// The math thread takes `Dst` back from the packer.
    MathLock,
    /// The math thread hands its `Dst` section to the packer.
    MathUnlock,
    /// The packer waits for the math thread's `Dst` section.
    PackLock,
    /// The packer hands `Dst` back to the math thread.
    PackUnlock,
}

// ---- operand accessors ----

impl Op {
    /// The `idx`-th operand, in the order [`Op::parameters`] walks them.
    pub fn param_at(&self, idx: usize) -> Option<OpId> {
        match *self {
            Op::Const { .. }
            | Op::Variable { .. }
            | Op::Cb { .. }
            | Op::Acc { .. }
            | Op::EndLoop
            | Op::EndReader
            | Op::EndCompute
            | Op::MathLock
            | Op::MathUnlock
            | Op::PackLock
            | Op::PackUnlock
            | Op::GridCoord { .. } => None,
            Op::Shape(_) => None,
            Op::Param { shape, .. } => [shape].get(idx).copied(),
            Op::Grid { x, y } => [x, y].get(idx).copied(),
            Op::VirtLoop { bound, .. } => [bound].get(idx).copied(),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                span,
                ..
            } => {
                let p = span_operands(span);
                [
                    Some(dst),
                    Some(src),
                    Some(dst_offset),
                    Some(src_offset),
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                ]
                .get(idx)
                .copied()
                .flatten()
            }
            // The coordinates a span names are values like any other, so they
            // are walked in field order after the buffer.
            Op::Expand {
                src,
                offset,
                pages,
                span,
                from,
            }
            | Op::ExpandPull {
                src,
                offset,
                pages,
                span,
                from,
            } => {
                let s = span_operands(span);
                let f = span_operands(from);
                [
                    Some(src),
                    Some(offset),
                    Some(pages),
                    s[0],
                    s[1],
                    s[2],
                    s[3],
                    f[0],
                    f[1],
                    f[2],
                    f[3],
                ]
                .get(idx)
                .copied()
                .flatten()
            }
            Op::Roll { src, span, by } => {
                let s = span_operands(span);
                [Some(src), Some(by[0]), Some(by[1]), s[0], s[1], s[2], s[3]]
                    .get(idx)
                    .copied()
                    .flatten()
            }
            Op::Load {
                buffer,
                offset,
                into,
                ..
            } => [buffer, offset].get(idx).copied().or_else(|| {
                // The seeded accumulator is an operand too: the load writes it,
                // so a pass that asks what a value's users are must see this
                // one.
                if idx == 2 { into } else { None }
            }),
            Op::Store {
                src,
                buffer,
                offset,
                ..
            } => [src, buffer, offset].get(idx).copied(),
            Op::FillCb { cb, value } => [cb, value].get(idx).copied(),
            Op::Cast { src, .. } | Op::Bitcast { src, .. } | Op::Unary { a: src, .. } => {
                [src].get(idx).copied()
            }
            Op::Transpose { src } => [src].get(idx).copied(),
            Op::Binary { a, b, .. } => [a, b].get(idx).copied(),
            Op::AccBinary { acc, x, .. } => [acc, x].get(idx).copied(),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => [cond, if_true, if_false].get(idx).copied(),
            Op::Matmul { acc, a, b, .. } => [acc, a, b].get(idx).copied(),
            Op::Sum { acc, x, s } => [acc, x, s].get(idx).copied(),
            Op::Max { acc, x, s } => [acc, x, s].get(idx).copied(),
            Op::Wait { cb, .. }
            | Op::Reserve { cb, .. }
            | Op::Push { cb, .. }
            | Op::Pop { cb, .. } => [cb].get(idx).copied(),
            _ => None,
        }
    }

    /// The operands this op reads, in program order.
    pub fn parameters(&self) -> Params<'_> {
        Params { op: self, idx: 0 }
    }

    /// The mutable counterpart of [`Op::parameters`], for a pass that rewrites
    /// operands (the allocator's reuse step).
    pub fn parameters_mut(&mut self) -> ParamsMut<'_> {
        match self {
            Op::Const { .. }
            | Op::Variable { .. }
            | Op::Cb { .. }
            | Op::Acc { .. }
            | Op::EndLoop
            | Op::EndReader
            | Op::EndCompute
            | Op::MathLock
            | Op::MathUnlock
            | Op::PackLock
            | Op::PackUnlock
            | Op::GridCoord { .. } => ParamsMut::Empty,
            Op::Shape(_) => ParamsMut::Empty,
            Op::Param { shape, .. } => ParamsMut::One(Some(shape)),
            Op::Grid { x, y } => ParamsMut::Two(Some(x), Some(y)),
            Op::VirtLoop { bound, .. } => ParamsMut::One(Some(bound)),
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                ..
            } => ParamsMut::Four([dst, src, dst_offset, src_offset].into_iter()),
            // A collective's span coordinates are names, not operands: the reuse
            // pass renames buffers, and nothing here may be rebound.
            Op::Expand { .. } | Op::ExpandPull { .. } | Op::Roll { .. } => ParamsMut::Empty,
            Op::Load {
                buffer,
                offset,
                into,
                ..
            } => ParamsMut::Three(Some(buffer), Some(offset), into.as_mut()),
            Op::Store {
                src,
                buffer,
                offset,
                ..
            } => ParamsMut::Three(Some(src), Some(buffer), Some(offset)),
            Op::FillCb { cb, value } => ParamsMut::Two(Some(cb), Some(value)),
            Op::Cast { src, .. } | Op::Bitcast { src, .. } | Op::Unary { a: src, .. } => {
                ParamsMut::One(Some(src))
            }
            Op::Transpose { src } => ParamsMut::One(Some(src)),
            Op::Binary { a, b, .. } => ParamsMut::Two(Some(a), Some(b)),
            Op::AccBinary { acc, x, .. } => ParamsMut::Two(Some(acc), Some(x)),
            Op::Select {
                cond,
                if_true,
                if_false,
            } => ParamsMut::Three(Some(cond), Some(if_true), Some(if_false)),
            Op::Matmul { acc, a, b, .. } => ParamsMut::Three(Some(acc), Some(a), Some(b)),
            Op::Sum { acc, x, s } => ParamsMut::Three(Some(acc), Some(x), Some(s)),
            Op::Max { acc, x, s } => ParamsMut::Three(Some(acc), Some(x), Some(s)),
            Op::Wait { cb, .. }
            | Op::Reserve { cb, .. }
            | Op::Push { cb, .. }
            | Op::Pop { cb, .. } => ParamsMut::One(Some(cb)),
            _ => ParamsMut::Empty,
        }
    }
}

// ---- the operand walk ----

pub struct Params<'a> {
    op: &'a Op,
    idx: usize,
}

impl Iterator for Params<'_> {
    type Item = OpId;

    fn next(&mut self) -> Option<OpId> {
        let param = self.op.param_at(self.idx)?;
        self.idx += 1;
        Some(param)
    }
}

/// [`Op::parameters_mut`]: the mutable operand lists. Each arm splits the
/// `&mut Op` once into disjoint fields, so no operand is borrowable twice.
pub enum ParamsMut<'a> {
    Empty,
    One(Option<&'a mut OpId>),
    Two(Option<&'a mut OpId>, Option<&'a mut OpId>),
    Three(
        Option<&'a mut OpId>,
        Option<&'a mut OpId>,
        Option<&'a mut OpId>,
    ),
    Four(std::array::IntoIter<&'a mut OpId, 4>),
    Slice(std::slice::IterMut<'a, OpId>),
}

impl<'a> Iterator for ParamsMut<'a> {
    type Item = &'a mut OpId;

    fn next(&mut self) -> Option<&'a mut OpId> {
        match self {
            ParamsMut::Empty => None,
            ParamsMut::One(a) => a.take(),
            ParamsMut::Two(a, b) => a.take().or_else(|| b.take()),
            ParamsMut::Three(a, b, c) => a.take().or_else(|| b.take()).or_else(|| c.take()),
            ParamsMut::Four(it) => it.next(),
            ParamsMut::Slice(it) => it.next(),
        }
    }
}

impl Op {
    pub(crate) const fn add_dma_reg(d: u8, a: u8, b: u8) -> Op {
        Op::AddDmaReg { d: d, a: a, b: b }
    }

    pub(crate) const fn addi(d: u8, s: u8, imm: i32) -> Op {
        Op::Addi {
            d: d,
            s: s,
            imm: imm,
        }
    }

    pub(crate) const fn alu_acc_ctrl(fp32: bool, zero_flag_src: bool) -> Op {
        Op::AluAccCtrl {
            fp32: fp32,
            zero_flag_src: zero_flag_src,
        }
    }

    pub(crate) const fn binary(op: BOp, a: OpId, b: OpId) -> Op {
        Op::Binary { op: op, a: a, b: b }
    }

    pub(crate) const fn binary_sfp(op: BinarySfpOp, a: LRegId, b: LRegId, d: LRegId) -> Op {
        Op::BinarySfp {
            op: op,
            a: a,
            b: b,
            d: d,
        }
    }

    pub(crate) const fn bne(a: u8, b: u8, imm: i32) -> Op {
        Op::Bne {
            a: a,
            b: b,
            imm: imm,
        }
    }

    pub(crate) const fn cb(dtype: DType, page: [Dim; 2], len: Dim) -> Op {
        Op::Cb {
            dtype: dtype,
            page: page,
            len: len,
        }
    }

    pub(crate) const fn cmdbuf_wr_reg(buffer: u8, register: u8, value: u8) -> Op {
        Op::CmdbufWrReg {
            buffer: buffer,
            register: register,
            value: value,
        }
    }

    pub(crate) const fn cmov(cond: u8, a: u8, b: u8, d: u8) -> Op {
        Op::Cmov {
            cond: cond,
            a: a,
            b: b,
            d: d,
        }
    }

    pub(crate) const fn const_op(dtype: DType, bits: u32) -> Op {
        Op::Const {
            dtype: dtype,
            bits: bits,
        }
    }

    pub(crate) const fn copy(
        dst: OpId,
        src: OpId,
        dst_offset: OpId,
        src_offset: OpId,
        shape: [Dim; 2],
        span: Span,
    ) -> Op {
        Op::Copy {
            dst: dst,
            src: src,
            dst_offset: dst_offset,
            src_offset: src_offset,
            shape: shape,
            span: span,
        }
    }

    pub(crate) const fn elw(
        op: ElwOp,
        bcast: Bcast,
        addr_mod: u32,
        clear: u32,
        src_banks: u8,
        accum: bool,
        reg: DstId,
        at: u32,
    ) -> Op {
        Op::Elw {
            op: op,
            bcast: bcast,
            addr_mod: addr_mod,
            clear: clear,
            src_banks: src_banks,
            accum: accum,
            reg: reg,
            at: at,
        }
    }

    pub(crate) const fn expand(src: OpId, offset: OpId, pages: OpId, span: Span, from: Span) -> Op {
        Op::Expand {
            src: src,
            offset: offset,
            pages: pages,
            span: span,
            from: from,
        }
    }

    pub(crate) const fn expand_pull(
        src: OpId,
        offset: OpId,
        pages: OpId,
        span: Span,
        from: Span,
    ) -> Op {
        Op::ExpandPull {
            src: src,
            offset: offset,
            pages: pages,
            span: span,
            from: from,
        }
    }

    pub(crate) const fn gapool(
        flip_src_b: bool,
        flip_src_a: bool,
        addr_mod: u32,
        reg: DstId,
        at: u32,
        src_banks: u8,
    ) -> Op {
        Op::Gapool {
            flip_src_b: flip_src_b,
            flip_src_a: flip_src_a,
            addr_mod: addr_mod,
            reg: reg,
            at: at,
            src_banks: src_banks,
        }
    }

    pub(crate) const fn gmpool(
        flip_src_b: bool,
        flip_src_a: bool,
        addr_mod: u32,
        arg_max: u32,
        reg: DstId,
        at: u32,
        src_banks: u8,
    ) -> Op {
        Op::Gmpool {
            flip_src_b: flip_src_b,
            flip_src_a: flip_src_a,
            addr_mod: addr_mod,
            arg_max: arg_max,
            reg: reg,
            at: at,
            src_banks: src_banks,
        }
    }

    pub(crate) const fn i_arith(op: IOp, d: u8, a: u8, b: u8) -> Op {
        Op::IArith {
            op: op,
            d: d,
            a: a,
            b: b,
        }
    }

    pub(crate) const fn incrwc(src_a: u32, src_b: u32, dst: u32) -> Op {
        Op::Incrwc {
            src_a: src_a,
            src_b: src_b,
            dst: dst,
        }
    }

    pub(crate) const fn l1_poll_below(base: u8, reg: u8, bound: u8) -> Op {
        Op::L1PollBelow {
            base: base,
            reg: reg,
            bound: bound,
        }
    }

    pub(crate) const fn l1_poll_non_zero(base: u8, reg: u8) -> Op {
        Op::L1PollNonZero {
            base: base,
            reg: reg,
        }
    }

    pub(crate) const fn lane_const(lreg: LRegId, bits: u32) -> Op {
        Op::LaneConst {
            lreg: lreg,
            bits: bits,
        }
    }

    pub(crate) const fn li(reg: u8, value: u32) -> Op {
        Op::Li {
            reg: reg,
            value: value,
        }
    }

    pub(crate) const fn load(
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
        into: Option<OpId>,
    ) -> Op {
        Op::Load {
            buffer: buffer,
            offset: offset,
            shape: shape,
            into: into,
        }
    }

    pub(crate) const fn load_arg(reg: u8, arg: i32) -> Op {
        Op::LoadArg { reg: reg, arg: arg }
    }

    pub(crate) const fn loop_op(count: u32) -> Op {
        Op::Loop { count: count }
    }

    pub(crate) const fn lw(reg: u8, base: u8, at: i32) -> Op {
        Op::Lw {
            reg: reg,
            base: base,
            at: at,
        }
    }

    pub(crate) const fn matmul(acc: OpId, a: OpId, b: OpId, b_transpose: bool) -> Op {
        Op::Matmul {
            acc: acc,
            a: a,
            b: b,
            b_transpose: b_transpose,
        }
    }

    pub(crate) const fn mova2d(
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        move8_rows: bool,
        reg: DstId,
        at: u32,
    ) -> Op {
        Op::Mova2d {
            use_dst32b_lo: use_dst32b_lo,
            src_row: src_row,
            addr_mod: addr_mod,
            move8_rows: move8_rows,
            reg: reg,
            at: at,
        }
    }

    pub(crate) const fn movb2d(
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        move8_rows: bool,
        move4_rows: bool,
        reg: DstId,
        at: u32,
    ) -> Op {
        Op::Movb2d {
            use_dst32b_lo: use_dst32b_lo,
            src_row: src_row,
            addr_mod: addr_mod,
            move8_rows: move8_rows,
            move4_rows: move4_rows,
            reg: reg,
            at: at,
        }
    }

    pub(crate) const fn movd2b(
        use_dst32b_lo: bool,
        src_row: u32,
        addr_mod: u32,
        move4_rows: bool,
        transpose: bool,
        reg: DstId,
        at: u32,
    ) -> Op {
        Op::Movd2b {
            use_dst32b_lo: use_dst32b_lo,
            src_row: src_row,
            addr_mod: addr_mod,
            move4_rows: move4_rows,
            transpose: transpose,
            reg: reg,
            at: at,
        }
    }

    pub(crate) const fn mvmul(
        reg: DstId,
        at: u32,
        addr_mod: u32,
        flip_a: bool,
        flip_b: bool,
        b_transpose: bool,
        src_banks: u8,
    ) -> Op {
        Op::Mvmul {
            reg: reg,
            at: at,
            addr_mod: addr_mod,
            flip_a: flip_a,
            flip_b: flip_b,
            b_transpose: b_transpose,
            src_banks: src_banks,
        }
    }

    pub(crate) const fn niu_reads_flushed(received: i32, issued: u8) -> Op {
        Op::NiuReadsFlushed {
            received: received,
            issued: issued,
        }
    }

    pub(crate) const fn niu_writes_flushed(acked: i32, issued: u8, outstanding: i32) -> Op {
        Op::NiuWritesFlushed {
            acked: acked,
            issued: issued,
            outstanding: outstanding,
        }
    }

    pub(crate) const fn pack_rows(rows: u32, last: bool) -> Op {
        Op::PackRows {
            rows: rows,
            last: last,
        }
    }

    pub(crate) const fn quasar_unpack_base(
        cb: CbId,
        unit: u8,
        offset: u32,
        extra: Option<u8>,
    ) -> Op {
        Op::QuasarUnpackBase {
            cb: cb,
            unit: unit,
            offset: offset,
            extra: extra,
        }
    }

    pub(crate) const fn rd_cfg(gpr: u8, cfg: u16) -> Op {
        Op::RdCfg { gpr: gpr, cfg: cfg }
    }

    pub(crate) const fn replay(index: u16, count: u16, exec: bool, load: bool) -> Op {
        Op::Replay {
            index: index,
            count: count,
            exec: exec,
            load: load,
        }
    }

    pub(crate) const fn rocc_poll(write: bool, reg: u8) -> Op {
        Op::RoccPoll {
            write: write,
            reg: reg,
        }
    }

    pub(crate) const fn select(cond: OpId, if_true: OpId, if_false: OpId) -> Op {
        Op::Select {
            cond: cond,
            if_true: if_true,
            if_false: if_false,
        }
    }

    pub(crate) const fn sem_get(sem: u8) -> Op {
        Op::SemGet { sem: sem }
    }

    pub(crate) const fn sem_poll_below(sem: u8, bound: u8) -> Op {
        Op::SemPollBelow {
            sem: sem,
            bound: bound,
        }
    }

    pub(crate) const fn sem_post(sem: u8) -> Op {
        Op::SemPost { sem: sem }
    }

    pub(crate) const fn sem_wait_no_get(sem: u8, before: u8) -> Op {
        Op::SemWaitNoGet {
            sem: sem,
            before: before,
        }
    }

    pub(crate) const fn set_dma_reg(value: u8, target: u8, high: bool) -> Op {
        Op::SetDmaReg {
            value: value,
            target: target,
            high: high,
        }
    }

    pub(crate) const fn set_dst_target(reg: DstId) -> Op {
        Op::SetDstTarget { reg: reg }
    }

    pub(crate) const fn set_pack_config(dtype: DType, mask: PackMask, l1_acc: bool) -> Op {
        Op::SetPackConfig {
            dtype: dtype,
            mask: mask,
            l1_acc: l1_acc,
        }
    }

    pub(crate) const fn set_pack_offset(reg: DstId, at: u32) -> Op {
        Op::SetPackOffset { reg: reg, at: at }
    }

    pub(crate) const fn setadcx(unit: u8, first: u32, count: u32) -> Op {
        Op::Setadcx {
            unit: unit,
            first: first,
            count: count,
        }
    }

    pub(crate) const fn setadcx_word(unit: u8, first: u32, count: u32) -> Op {
        Op::SetadcxWord {
            unit: unit,
            first: first,
            count: count,
        }
    }

    pub(crate) const fn setadczw(
        u0: bool,
        u1: bool,
        z0: Option<u32>,
        z1: Option<u32>,
        w0: Option<u32>,
        w1: Option<u32>,
    ) -> Op {
        Op::Setadczw {
            u0: u0,
            u1: u1,
            z0: z0,
            z1: z1,
            w0: w0,
            w1: w1,
        }
    }

    pub(crate) const fn setrwc(
        src_a: u32,
        src_b: u32,
        dst: u32,
        flip_src_a: bool,
        flip_src_b: bool,
        dst_cr: bool,
    ) -> Op {
        Op::Setrwc {
            src_a: src_a,
            src_b: src_b,
            dst: dst,
            flip_src_a: flip_src_a,
            flip_src_b: flip_src_b,
            dst_cr: dst_cr,
        }
    }

    pub(crate) const fn sfp_abs(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpAbs {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_arecip(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpArecip {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_cast(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpCast {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_encc(first: u32, second: u32, mod1: u32) -> Op {
        Op::SfpEncc {
            first: first,
            second: second,
            mod1: mod1,
        }
    }

    pub(crate) const fn sfp_exexp(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpExexp {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_exman(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpExman {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_gt(mod1: u32, fp32: bool, vc: LRegId, vd: LRegId) -> Op {
        Op::SfpGt {
            mod1: mod1,
            fp32: fp32,
            vc: vc,
            vd: vd,
        }
    }

    pub(crate) const fn sfp_iadd(imm: u32, a: LRegId, d: LRegId, mod1: u32) -> Op {
        Op::SfpIadd {
            imm: imm,
            a: a,
            d: d,
            mod1: mod1,
        }
    }

    pub(crate) const fn sfp_le(mod1: u32, fp32: bool, vc: LRegId, vd: LRegId) -> Op {
        Op::SfpLe {
            mod1: mod1,
            fp32: fp32,
            vc: vc,
            vd: vd,
        }
    }

    pub(crate) const fn sfp_mad(mod1: u32, a: LRegId, b: LRegId, c: LRegId, d: LRegId) -> Op {
        Op::SfpMad {
            mod1: mod1,
            a: a,
            b: b,
            c: c,
            d: d,
        }
    }

    pub(crate) const fn sfp_mov(a: LRegId, d: LRegId) -> Op {
        Op::SfpMov { a: a, d: d }
    }

    pub(crate) const fn sfp_mul24(upper: bool, a: LRegId, b: LRegId, d: LRegId) -> Op {
        Op::SfpMul24 {
            upper: upper,
            a: a,
            b: b,
            d: d,
        }
    }

    pub(crate) const fn sfp_setcc(mod1: u32, a: LRegId) -> Op {
        Op::SfpSetcc { mod1: mod1, a: a }
    }

    pub(crate) const fn sfp_shft(mod1: u32, amount: LRegId, a: LRegId, d: LRegId) -> Op {
        Op::SfpShft {
            mod1: mod1,
            amount: amount,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfp_stoch_rnd(mod1: u32, a: LRegId, d: LRegId) -> Op {
        Op::SfpStochRnd {
            mod1: mod1,
            a: a,
            d: d,
        }
    }

    pub(crate) const fn sfpload(lreg: LRegId, reg: DstId, at: u32, dtype: DType) -> Op {
        Op::Sfpload {
            lreg: lreg,
            reg: reg,
            at: at,
            dtype: dtype,
        }
    }

    pub(crate) const fn sfpstore(lreg: LRegId, reg: DstId, at: u32, dtype: DType) -> Op {
        Op::Sfpstore {
            lreg: lreg,
            reg: reg,
            at: at,
            dtype: dtype,
        }
    }

    pub(crate) const fn stallwait(block: u32, cond: u32) -> Op {
        Op::Stallwait {
            block: block,
            cond: cond,
        }
    }

    pub(crate) const fn store(
        src: OpId,
        buffer: OpId,
        offset: OpId,
        shape: [Dim; 2],
        add: bool,
    ) -> Op {
        Op::Store {
            src: src,
            buffer: buffer,
            offset: offset,
            shape: shape,
            add: add,
        }
    }

    pub(crate) const fn sw(value: u8, base: u8, at: i32) -> Op {
        Op::Sw {
            value: value,
            base: base,
            at: at,
        }
    }

    pub(crate) const fn thread_word(addr: u16, value: u16) -> Op {
        Op::ThreadWord {
            addr: addr,
            value: value,
        }
    }

    pub(crate) const fn unary_sfp(op: UnarySfpOp, a: LRegId, d: LRegId) -> Op {
        Op::UnarySfp { op: op, a: a, d: d }
    }

    pub(crate) const fn unpack_config(
        unit: u8,
        to_src: bool,
        dtype: DType,
        haloize: bool,
        add_dest_cntr: bool,
        ch1_z_stride: u32,
    ) -> Op {
        Op::UnpackConfig {
            unit: unit,
            to_src: to_src,
            dtype: dtype,
            haloize: haloize,
            add_dest_cntr: add_dest_cntr,
            ch1_z_stride: ch1_z_stride,
        }
    }

    pub(crate) const fn unpacr(unit: u8, count: u32, flip: bool, addr_mode: u8) -> Op {
        Op::Unpacr {
            unit: unit,
            count: count,
            flip: flip,
            addr_mode: addr_mode,
        }
    }

    pub(crate) const fn unpacr_word(unit: u8, flip: bool, addr_mode: u8) -> Op {
        Op::UnpacrWord {
            unit: unit,
            flip: flip,
            addr_mode: addr_mode,
        }
    }

    pub(crate) const fn wrcfg(input: u8, cfg: u16) -> Op {
        Op::Wrcfg {
            input: input,
            cfg: cfg,
        }
    }

    pub(crate) const fn zerosrc(
        zero_val: bool,
        write_mode: bool,
        bank_mask: bool,
        clear_src_b: bool,
        clear_src_a: bool,
    ) -> Op {
        Op::Zerosrc {
            zero_val: zero_val,
            write_mode: write_mode,
            bank_mask: bank_mask,
            clear_src_b: clear_src_b,
            clear_src_a: clear_src_a,
        }
    }
}

impl Op {
    pub(crate) fn acc(dtype: DType, shape: [Dim; 2]) -> Op {
        Op::Acc {
            dtype: dtype,
            shape: shape,
        }
    }

    pub(crate) fn increment(reg: u8) -> Op {
        Op::Increment { reg: reg }
    }

    pub(crate) fn param(dtype: DType, shape: OpId, mutable: bool) -> Op {
        Op::Param {
            dtype: dtype,
            shape: shape,
            mutable: mutable,
        }
    }

    pub(crate) fn pop(cb: OpId, n: Dim) -> Op {
        Op::Pop { cb: cb, n: n }
    }

    pub(crate) fn repeat(len: u16, count: u16) -> Op {
        Op::Repeat {
            len: len,
            count: count,
        }
    }

    pub(crate) fn roll(src: OpId, span: Span, by: [OpId; 2]) -> Op {
        Op::Roll {
            src: src,
            span: span,
            by: by,
        }
    }

    pub(crate) fn sem_wait(sem: u8, before: u8) -> Op {
        Op::SemWait {
            sem: sem,
            before: before,
        }
    }

    pub(crate) fn semset(sem: u8, value: u8) -> Op {
        Op::Semset {
            sem: sem,
            value: value,
        }
    }

    pub(crate) fn unary(op: UOp, a: OpId) -> Op {
        Op::Unary { op: op, a: a }
    }

    pub(crate) fn virt_loop(bound: OpId, unroll: bool) -> Op {
        Op::VirtLoop {
            bound: bound,
            unroll: unroll,
        }
    }

    pub(crate) fn wait(cb: OpId, n: Dim) -> Op {
        Op::Wait { cb: cb, n: n }
    }
}
