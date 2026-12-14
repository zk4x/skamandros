// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Give a `store` immediately followed by a `load` of the same page its own
//! circular buffer: tt-metal's roundtrip, not an elision.
//!
//! `store 32,32 %b [0] = %v; load 32,32 %t = %b [0]` is a `Dst -> L1 -> Dst`
//! roundtrip. tt-metal expresses it as `pack_tile` + `CircularBuffer(o).push_back`
//! then `wait_front` + unpack + `pop_front` (`chunk_gdn_math.hpp:1093-1095`:
//! "the next block's unpacker must not run ahead of this block's packer").
//! On the buffer the pair shared, the load's `wait_front` and the another
//! access's `push_back` on the same page form a packer/unpacker cycle, and the
//! deadlock check refuses the launch.
//!
//! This pass keeps both ops and moves them to a fresh one-page `Op::Cb`, so
//! `sync_cbs` places a `reserve`/`push` on the store and a `wait`/`pop` on the
//! load of that buffer: the consumer's unpack waits for the producer's pack,
//! and neither waits on a page another access holds. A load that reads a page
//! written further back is left alone.

use std::collections::{BTreeMap, BTreeSet};

use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

/// Elide every adjacent `store`/`load` pair of one page.
impl Kernel {
    pub fn round_trips(&mut self) -> Result<(), ttStatus> {
        // The op list in program order, so a store can be followed past the
        // scalar/index arithmetic the parser emits between the two statements: the
        // text is `store %b [0]; load %t = %b [0]`, but the parsed list has the
        // offset chains between them.
        let order: Vec<OpId> = self.ops().map(|(id, _)| id).collect();
        let barrier = |op: &Op| {
            matches!(
                op,
                Op::Load { .. }
                | Op::Store { .. }
                | Op::Copy { .. }
                | Op::Expand { .. }
                | Op::ExpandPull { .. }
                | Op::FillCb { .. }
                // The pair runs once per trip, in one straight-line body. A
                // loop marker between the two is not the tt-metal roundtrip:
                // the store and the load then run a different number of
                // times (a store before the loop and a load inside it is a
                // carried value, not a roundtrip), and moving the pair off
                // its page would split the carried buffer into one cb the
                // prologue fills and another the loop rewrites.
                | Op::VirtLoop { .. }
                | Op::VirtEndLoop
                | Op::EndReader
                | Op::EndCompute
            )
        };
        let mut candidates: Vec<(OpId, OpId, OpId, OpId)> = Vec::new(); // store, load, src, buffer
        for (i, id) in order.iter().enumerate() {
            let Op::Store {
                src,
                buffer,
                offset,
                shape,
                ..
            } = self.ops[*id].op
            else {
                continue;
            };
            let Some(store_offset) = self.const_i32(offset) else {
                continue;
            };
            for next in order.iter().skip(i + 1) {
                let op = &self.ops[*next].op;
                if !barrier(op) {
                    continue;
                }
                if let Op::Load {
                    buffer: load_buffer,
                    offset: load_offset,
                    shape: load_shape,
                    into: None,
                } = *op
                {
                    // A store into a bf16 buffer rounds (the packer converts), so
                    // its load returns a bf16 value: aliasing that load to the f32
                    // source changes the dtype every later op sees. Elide only a
                    // same-dtype round-trip, where the page is a pure copy.
                    // Only a tile-for-tile round-trip: the alias must keep the
                    // value's register shape, and a row/column page's value is a
                    // different register shape from the store's source.
                    let same_dtype = self.dtype(src) == self.dtype(buffer)
                        && self.shape(src) == crate::dtype::RegShape::Tile;
                    if same_dtype
                        && load_buffer == buffer
                        && load_shape == shape
                        && self.const_i32(load_offset) == Some(store_offset)
                    {
                        candidates.push((*id, *next, src, buffer));
                    }
                }
                break;
            }
        }
        // Every load of a buffer must be covered, or removing the store leaves a
        // later read with no writer:
        //   store; load; load  -- the second load would lose its page.
        let mut loads_of: BTreeMap<OpId, Vec<OpId>> = BTreeMap::new();
        for (id, op) in self.ops() {
            if let Op::Load { buffer, .. } = *op {
                loads_of.entry(buffer).or_default().push(id);
            }
        }
        let covered: BTreeSet<(OpId, OpId)> = candidates
            .iter()
            .map(|(_, load, _, buffer)| (*buffer, *load))
            .collect();
        let every_load_covered: BTreeMap<OpId, bool> = loads_of
            .iter()
            .map(|(buffer, loads)| {
                (
                    *buffer,
                    loads.iter().all(|l| covered.contains(&(*buffer, *l))),
                )
            })
            .collect();
        let mut pairs: Vec<(OpId, OpId, OpId)> = Vec::new();
        for (store, load, src, buffer) in &candidates {
            if every_load_covered.get(buffer).copied().unwrap_or(false) {
                pairs.push((*store, *load, *src));
            }
        }
        // An interior op (the index arithmetic the parser emits between the two
        // statements) may be shared with an access outside the pair: unlinking the
        // span would then leave a live op reading a value nothing computes. Keep
        // only the pairs whose whole span is private.
        let position: BTreeMap<OpId, usize> =
            order.iter().enumerate().map(|(i, id)| (*id, i)).collect();
        let mut private: Vec<(OpId, OpId, OpId)> = Vec::new();
        for (store, load, src) in &pairs {
            let (from, to) = (position[store], position[load]);
            let inside: BTreeSet<OpId> = order[from + 1..=to].iter().copied().collect();
            let mut used_outside = false;
            for (at, (id, op)) in self.ops().enumerate() {
                if inside.contains(&id) || id == *store {
                    continue;
                }
                let _ = at;
                for param in op.parameters() {
                    // The load's own result is what the aliasing rewrites; only an
                    // interior value read from outside the span makes it private.
                    if inside.contains(&param) && param != *load {
                        used_outside = true;
                    }
                }
            }
            if !used_outside {
                private.push((*store, *load, *src));
            }
        }
        let pairs = private;
        if pairs.is_empty() {
            return Ok(());
        }
        // Materialise the roundtrip as tt-metal does: the value goes to a circular
        // buffer (`pack_tile` + `push_back`) and is read back (`wait_front` +
        // unpack + `pop_front`). A dedicated one-page buffer for the pair is what
        // makes that legal: on the shared buffer the load waits for a push on a
        // page another access is still holding, which is the packer/unpacker cycle
        // this pass exists to remove. The store and load stay in the program, so
        // `sync_cbs` derives the `reserve`/`push` and `wait`/`pop` around them.
        let mut moved = 0usize;
        for (store, load, src) in pairs {
            let Op::Store { shape, .. } = self.ops[store].op else {
                continue;
            };
            let dtype = self.dtype(src);
            let cb = self.insert_before(
                self.head,
                OpKind::Virtual,
                Op::Cb {
                    dtype,
                    page: shape,
                    len: 1,
                },
            );
            let zero = self.insert_before(
                self.head,
                OpKind::Virtual,
                Op::Const {
                    dtype: crate::dtype::INDEX,
                    bits: 0,
                },
            );
            if let Op::Store { buffer, offset, .. } = &mut self.ops[store].op {
                *buffer = cb;
                *offset = zero;
            }
            if let Op::Load { buffer, offset, .. } = &mut self.ops[load].op {
                *buffer = cb;
                *offset = zero;
            }
            moved += 1;
        }
        if std::env::var("SKAM_EDGES").is_ok() {
            eprintln!(
                "SKAM_EDGES roundtrip: {moved} store/load pair(s) moved to their own circular buffer"
            );
        }
        Ok(())
    }
}
