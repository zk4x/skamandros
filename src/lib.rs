// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `libskamandros.so`: a Tenstorrent kernel compiler and driver for Blackhole.
//!
//! The C ABI is `abi`, the module a consumer links and calls (`ttCompile`,
//! `ttLaunch`, the transfers beside them). Everything else is private except
//! [`card_state`], the card's persistent wedge state, which the `skam` binary
//! and the card wrapper use to refuse a wedged board and to clear it only on the
//! owner's confirmation.
#![allow(non_snake_case)] // the C ABI's names are the caller's, not Rust's.

pub mod abi;
pub mod card_state;

mod add_cbs;
mod alloc;
mod compile;
mod debug;
mod deadlock;
mod device;
mod encode;
mod fuse_matmul_transpose;
mod host_cache;
mod host_dma;
mod ir;
mod kmd;
mod licm;
mod lock_dst;
mod lower;
mod mir;
mod module;
mod mover;
mod optimize;
mod pacing;
mod program_cache;
mod quasar_mover;
mod queue;
mod residency;
mod riscv;
mod runtime;
mod slab;
mod status;
mod sync_cbs;
mod unfold;
mod unroll;
mod verify;
#[cfg(test)]
mod zz_dstproof; // TEMPORARY: Dst-capacity bound probe (owner order 2026-11-25).

/// The hash set zyx's `Slab` keeps its free list in. zyx uses the crate's own
/// `FHasher`; with no equivalent here the standard hasher stands in, which
/// changes nothing the slab observes.
type Set<T> = std::collections::HashSet<
    T,
    std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>,
>;

#[cfg(test)]
mod ir_tests;
