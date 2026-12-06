// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Elide a `store` immediately followed by a `load` of the same page.
//!
//! `store 32,32 %b [0] = %v; load 32,32 %t = %b [0]` is a `Dst -> L1 -> Dst`
//! round-trip with nothing between the two ends. In CUDA it is
//! `smem[t] = v; t = smem[t];` and the compiler deletes it. Here the store is a
//! packer write and the load an unpacker read, so the pair becomes a
//! packer->unpacker semaphore; two of those inside one loop body close a cycle
//! through the packer and the model refuses the launch (the `gdn_fused` wedge,
//! NOTES (26)). No capacity or credit can repair a spill that was never needed:
//! the value is already a register.
//!
//! The pair is elided by aliasing the load's result to the stored value and
//! unlinking both ops. This is a local dead-store elimination: the store's only
//! reader is the immediately following load, so no other op can observe the
//! page write it removes. A load that reads a page written further back is left
//! alone.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{Kernel, Op, OpId};
use crate::status::ttStatus;

/// Elide every adjacent `store`/`load` pair of one page.
pub fn round_trips(k: &mut Kernel) -> Result<(), ttStatus> {
    // The op list in program order, so a store can be followed past the
    // scalar/index arithmetic the parser emits between the two statements: the
    // text is `store %b [0]; load %t = %b [0]`, but the parsed list has the
    // offset chains between them.
    let order: Vec<OpId> = k.ops().map(|(id, _)| id).collect();
    let barrier = |op: &Op| {
        matches!(
            op,
            Op::Load { .. }
                | Op::Store { .. }
                | Op::Copy { .. }
                | Op::Expand { .. }
                | Op::ExpandPull { .. }
                | Op::FillCb { .. }
        )
    };
    let mut candidates: Vec<(OpId, OpId, OpId, OpId)> = Vec::new(); // store, load, src, buffer
    for (i, id) in order.iter().enumerate() {
        let Op::Store {
            src,
            buffer,
            offset,
            shape,
        } = k.ops[*id].op
        else {
            continue;
        };
        let Some(store_offset) = k.const_i32(offset) else {
            continue;
        };
        for next in order.iter().skip(i + 1) {
            let op = &k.ops[*next].op;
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
                let same_dtype = k.info(src).dtype == k.info(buffer).dtype
                    && k.info(src).shape == crate::ir::RegShape::Tile;
                if same_dtype
                    && load_buffer == buffer
                    && load_shape == shape
                    && k.const_i32(load_offset) == Some(store_offset)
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
    for (id, op) in k.ops() {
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
        .map(|(buffer, loads)| (*buffer, loads.iter().all(|l| covered.contains(&(*buffer, *l)))))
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
    let position: BTreeMap<OpId, usize> = order
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let mut private: Vec<(OpId, OpId, OpId)> = Vec::new();
    for (store, load, src) in &pairs {
        let (from, to) = (position[store], position[load]);
        let inside: BTreeSet<OpId> = order[from + 1..=to].iter().copied().collect();
        let mut used_outside = false;
        for (at, (id, op)) in k.ops().enumerate() {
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
    let dead_len = pairs.len();
    let mut map: BTreeMap<OpId, OpId> = BTreeMap::new();
    let mut dead: Vec<(OpId, OpId)> = Vec::new();
    for (store, load, src) in pairs {
        let mut value = src;
        while let Some(next) = map.get(&value).copied() {
            value = next;
        }
        map.insert(load, value);
        dead.push((store, load));
    }
    let mut id = k.head;
    while !id.is_null() {
        let next = k.ops[id].next;
        // A sparse substitution, not `ir::renumber`: that one builds a full
        // translation for a copied program and refuses any id it is not given.
        for param in k.ops[id].op.parameters_mut() {
            if let Some(to) = map.get(param).copied() {
                *param = to;
            }
        }
        id = next;
    }
    // Splice each pair out as one unit: the store and the load may hold
    // unrelated index ops between them in the list, so the two are *not*
    // adjacent and unlinking them one at a time strands those ops. The pair is
    // a value copy, so the whole span from the store to the load is dead only
    // when the between-ops have no other use; the check above already required
    // the buffer's every load to be covered, and the between-ops are scalar
    // arithmetic of this program. Relink across both ends and leave the
    // interior reachable from no head.
    for (store, load) in dead {
        let prev = k.ops[store].prev;
        let next = k.ops[load].next;
        if prev.is_null() {
            k.head = next;
        } else {
            k.ops[prev].next = next;
        }
        if next.is_null() {
            k.tail = prev;
        } else {
            k.ops[next].prev = prev;
        }
        k.ops[store].prev = OpId::NULL;
        k.ops[store].next = OpId::NULL;
        k.ops[load].prev = OpId::NULL;
        k.ops[load].next = OpId::NULL;
    }
    if std::env::var("SKAM_EDGES").is_ok() {
        eprintln!("SKAM_EDGES elide: {dead_len} store/load round-trip(s) removed");
    }
    Ok(())
}
