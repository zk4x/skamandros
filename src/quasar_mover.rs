// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! A Quasar data mover's NoC program: the words a DM hart runs to move bytes.
//!
//! On Blackhole a mover pushes Tensix instructions and programs the NIU through
//! its memory-mapped register block. On Quasar a mover is an RV64 hart with no
//! Tensix queue of its own: it programs one of the overlay's command buffers
//! through RoCC instructions and fires the transaction with another
//! (`tt_isa::arch::quasar::issue`). The sequence transcribed here is tt-metal's
//! `ncrisc_noc_fast_read` / `ncrisc_noc_fast_write`
//! (`hw/inc/internal/tt-2xx/quasar/noc_nonblocking_api_v2.h:32-125`), and the
//! completion test is `ncrisc_noc_reads_flushed` / `..._nonposted_writes_sent`
//! (`noc_cmd_buf_common.h:487-509`).
//!
//! Two details are the hardware's, not a choice:
//!
//! * The **read** command buffer's return coordinate is this tile, so a read
//!   lands in local L1; the **write** buffer's source coordinate is this tile.
//!   A tile names itself as `x | y << 6` (`noc_parameters.h`'s
//!   `NOC_XY_ENCODING`).
//! * A transfer's address is `coordinate << 36 | local offset`: the low 36 bits
//!   are the address inside the target and everything above names the tile
//!   (`NOC_ADDR_COORD_SHIFT`, `noc_cmd_buf_common.h:41-46`). A DRAM channel is
//!   such a tile, which is why a DRAM read is a read from the channel's
//!   endpoint at the page's offset.

/// Command-buffer register indices, `TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_*_
/// REG_OFFSET / 8` (`tt-2xx/tt-2.0.1/meta/registers/tt_rocc_accel_reg.h`).
pub mod register {
    /// `SRC_ADDR` and `SRC_COORD`: where the data comes from.
    pub const SRC_ADDR: u8 = 0x20 / 8;
    pub const SRC_COORD: u8 = 0x38 / 8;
    /// `DEST_ADDR` and `DEST_COORD`: where it goes.
    pub const DEST_ADDR: u8 = 0x40 / 8;
    pub const DEST_COORD: u8 = 0x58 / 8;
    /// `LEN_BYTES`: the transfer's size.
    pub const LEN_BYTES: u8 = 0x60 / 8;
    /// The request and response virtual channels.
    pub const REQ_VC: u8 = 0x68 / 8;
    pub const RESP_VC: u8 = 0x80 / 8;
    /// `MISC`: the transaction's kind.
    pub const MISC: u8 = (0x140 / 8) as u8;
    /// `INLINE_DATA`: the increment an atomic carries (`noc_nonblocking_api_v2.h:342-375`).
    pub const INLINE_DATA: u8 = (0xF8 / 8) as u8;
    /// `MCAST_DESTS`: the number of receivers a multicast tracks acks for
    /// (`noc_nonblocking_api_v2.h:104-108`).
    pub const MCAST_DESTS: u8 = (0x108 / 8) as u8;
}

/// The command buffers tt-metal keeps for each kind of transaction
/// (`OVERLAY_WR_CMD_BUF`, `OVERLAY_RD_CMD_BUF`).
pub const WRITE_BUFFER: u8 = 0;
pub const READ_BUFFER: u8 = 1;

/// `CMD_BUF_MISC_WRITE_TRANS`, `_MULTICAST`, `_LINKED`
/// (`noc_cmd_buf_common.h:74-86`).
pub const MISC_WRITE_TRANS: u32 = 1 << 9;
/// A unicast write's `MISC` (`CMD_BUF_MISC_WRITE`): `write_trans` alone.
pub const MISC_WRITE: u32 = MISC_WRITE_TRANS;
pub const MISC_MULTICAST: u32 = 1 << 3;
pub const MISC_LINKED: u32 = 1 << 0;
/// `CMD_BUF_MISC_ATOMIC_TRANS | CMD_BUF_MISC_SRC_INCLUDE`: a non-posted
/// atomic increment, as `noc_fast_atomic_increment` builds it
/// (`noc_nonblocking_api_v2.h:341-345`).
pub const MISC_ATOMIC: u32 = (1 << 10) | (1 << 5);

/// Virtual channels (`noc_cmd_buf_common.h:53-67`).
pub const REQ_VC: u32 = 1;
pub const RESP_VC_READ: u32 = 12;
pub const RESP_VC_WRITE: u32 = 13;
/// `NOC_OVERLAY_MCAST_REQ_VC` / `NOC_OVERLAY_MCAST_RESP_VC`
/// (`noc_cmd_buf_common.h:59-60`).
pub const MCAST_REQ_VC: u32 = 8;
pub const MCAST_RESP_VC: u32 = 14;
/// The simple command buffer's index, `OVERLAY_AT_CMD_BUF = 2`
/// (`noc_cmd_buf_common.h:40`): the one atomic and inline transactions use.
pub const SIMPLE_BUFFER: u8 = 2;

/// The largest transfer one issue moves:
/// `NOC_OVERLAY_MAX_BYTES_IN_PACKET` (`noc_cmd_buf_common.h:74`).
pub const MAX_BYTES: u32 = tt_isa::arch::quasar::noc::MAX_REQUEST_BYTES;
