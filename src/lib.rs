// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `libskamandros.so`: a Tenstorrent kernel compiler and driver for Blackhole.
//!
//! The C ABI is `abi`, the module a consumer links and calls (`ttCompile`,
//! `ttLaunch`, the transfers beside them). Everything else is private except
//! [`card_state`], the card's persistent wedge state, which the `skam` binary
//! and the card wrapper use to refuse a wedged board and to clear it only on the
//! caller's confirmation.
#![allow(non_snake_case)] // the C ABI's names are the caller's, not Rust's.

#[macro_use]
mod fail;

pub mod abi;
pub mod card_state;

mod alloc;
pub mod compile;
mod debug;
pub mod device;
mod elide;
pub mod encode;
mod fuse_matmul_transpose;
mod host_dma;
pub mod ir;
pub mod kernel;
mod kmd;
mod licm;
mod lock_dst;
pub mod lower;
pub mod mir;
mod module;
mod mover;
pub mod op;
mod optimize;
mod deadlock;
mod program_cache;
mod quasar_mover;
mod queue;
mod residency;
pub mod riscv;
pub mod runtime;
mod slab;
pub mod status;
mod sync_cbs;
mod unfold;
mod unroll;
mod verify;

/// The host/device wire layout, shared verbatim with the firmware (the same
/// file, `firmware/src/wire.rs`).
#[path = "../firmware/src/wire.rs"]
pub mod wire;

/// The hash set zyx's `Slab` keeps its free list in. zyx uses the crate's own
/// `FHasher`; with no equivalent here the standard hasher stands in, which
/// changes nothing the slab observes.
type Set<T> = std::collections::HashSet<
    T,
    std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>,
>;

#[cfg(test)]
mod ir_tests;
