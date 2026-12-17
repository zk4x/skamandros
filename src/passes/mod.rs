// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The passes, one file each, one method on [`crate::kernel::Kernel`] each.
//!
//! A pass is a method because the program is one value: it reads the op list,
//! rewrites it, and leaves the same value in the new state. The order is the
//! one that is correct — the text ops are lowered, then allocated and fused,
//! then synchronized, then encoded:
//!
//! - [`lower`] rewrites every text op into the machine ops that implement it,
//!   in place, and mints the `DstId`/lane/cb ids the text names;
//! - [`alloc`] fuses the row bodies and settles every id onto a physical slot;
//! - [`sync_cbs`] places the page crossings, and [`reg_sync::reg_sync`] derives
//!   every `DstId` semaphore from the allocated accesses;
//! - [`deadlock`] refuses a launch whose five roles can block each other
//!   forever, and [`encode`] writes the words.

pub(crate) mod alloc;
pub(crate) mod coalesce_copy_loops;
pub(crate) mod dce;
pub(crate) mod deadlock;
pub(crate) mod debug;
pub(crate) mod elide;
pub(crate) mod encode;
pub(crate) mod fuse;
pub(crate) mod fuse_matmul_transpose;
pub(crate) mod licm;
pub(crate) mod lower;
pub(crate) mod mover;
pub(crate) mod peephole;
pub(crate) mod reg_sync;
pub(crate) mod residency;
pub(crate) mod strength_reduce;
pub(crate) mod sync_cbs;
pub(crate) mod unfold;
pub(crate) mod unpack_context;
pub(crate) mod unroll;
pub(crate) mod verify;
