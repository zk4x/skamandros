// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Cross-chunk residency planning: private resident copies for a page many
//! chunk consumers read.
//!
//! A weight-derived page that one trip publishes and several chunk consumers
//! read (the prefill L1-partials body stage `%bv`: one dequantised field page
//! read by every token group of the K trip) cannot share one circular buffer
//! under the hand-off counting: one push against N pops runs the counters
//! negative, and `check_cbs_balanced` refuses the program. The resident form
//! the counters can express is one resident copy per consumer generation:
//! each chunk consumer holds its own page for the generation, reloaded
//! device-side every generation (the re-store below), never re-staged by the
//! host (weights are DRAM parameters; the host stages nothing per chunk).
//!
//! `reside` plans that form before `sync_cbs` places hand-offs: a buffer with
//! exactly one constant-offset store and two or more constant-offset loads of
//! the same slot in the same loop trip keeps its first load and deals every
//! further load a private buffer, stored from the same value in the same trip.
//! One publish and one consume per buffer per generation is exactly balanced,
//! and every consumer still reads the trip's value bit for bit.
//!
//! The boundary: a page whose consumers read different slots, or whose store
//! is not in the consumers' trip, is not this shape and is left untouched for
//! the later passes to refuse with their own reasons. The shared-resident
//! form (one publish, N free re-reads) needs the block rule to stop a `Load`
//! from consuming (§37 of NOTES.md); until that lands this is the form.

use std::collections::BTreeMap;

use crate::ir::{Kernel, Op, OpId};
use crate::status::ttStatus;

/// Plan and apply the resident copies. Runs on the `add_movers` program,
/// before `sync_cbs` places hand-offs.
pub fn reside(k: &mut Kernel) -> Result<(), ttStatus> {
    let plans = plan(k);
    if std::env::var_os("SKAM_RESIDENCY").is_some() {
        for plan in &plans {
            eprintln!(
                "residency: buffer {} slot {} serves {} chunk reads in one generation: {} private copies",
                plan.buffer.0,
                plan.slot,
                plan.loads.len(),
                plan.loads.len() - 1,
            );
        }
    }
    apply(k, &plans)
}

/// One resident page: the buffer, the slot every access names, the trip's
/// store, and the trip's loads in program order.
struct Resident {
    buffer: OpId,
    slot: i32,
    store: OpId,
    loads: Vec<OpId>,
}

/// The resident pages of `k`: at most one per buffer, in program order.
fn plan(k: &Kernel) -> Vec<Resident> {
    // The enclosing loop bounds at every op: the generation a page is
    // resident for. Bounds are compared by id; the movers rebuild a bound per
    // segment they copy a loop into, so two segments of one loop are two
    // generations and never share a copy.
    let mut generations: BTreeMap<OpId, Vec<OpId>> = BTreeMap::new();
    let mut stack: Vec<OpId> = Vec::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Loop { bound, .. } => {
                generations.insert(id, stack.clone());
                stack.push(bound);
            }
            Op::EndLoop => {
                generations.insert(id, stack.clone());
                stack.pop();
            }
            _ => {
                generations.insert(id, stack.clone());
            }
        }
    }
    // The accesses per buffer, in program order.
    struct Access {
        id: OpId,
        store_src: Option<OpId>,
    }
    let mut buffers: BTreeMap<OpId, Vec<Access>> = BTreeMap::new();
    let mut disqualified: BTreeMap<OpId, bool> = BTreeMap::new();
    for (id, op) in k.ops() {
        match *op {
            Op::Store { buffer, .. } => {
                buffers.entry(buffer).or_default().push(Access {
                    id,
                    store_src: Some(id),
                });
            }
            Op::Load { buffer, .. } => {
                buffers.entry(buffer).or_default().push(Access {
                    id,
                    store_src: None,
                });
            }
            Op::Copy { dst, src, .. } => {
                // A copy moves a page through the hand-offs on its own; a
                // buffer a copy touches keeps its own counting.
                disqualified.insert(dst, true);
                disqualified.insert(src, true);
            }
            Op::FillCb { cb, .. } => {
                disqualified.insert(cb, true);
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (buffer, accesses) in &buffers {
        if disqualified.get(buffer).copied().unwrap_or(false) {
            continue;
        }
        // The declaration: only an unblocked single-shape page qualifies.
        let (page, len) = match *k.at(*buffer) {
            Op::Cb {
                page, len, block, ..
            } => {
                if block.is_some() {
                    continue;
                }
                (page, len)
            }
            _ => continue,
        };
        let _ = (page, len);
        let stores: Vec<OpId> = accesses
            .iter()
            .filter(|a| a.store_src.is_some())
            .map(|a| a.id)
            .collect();
        let loads: Vec<OpId> = accesses
            .iter()
            .filter(|a| a.store_src.is_none())
            .map(|a| a.id)
            .collect();
        if stores.len() != 1 || loads.len() < 2 {
            continue;
        }
        let store = stores[0];
        let (src, store_buffer, offset) = match *k.at(store) {
            Op::Store { src, buffer, offset, .. } => (src, buffer, offset),
            _ => continue,
        };
        let _ = src;
        if store_buffer != *buffer {
            continue;
        }
        let Some(slot) = k.const_i32(offset) else {
            continue;
        };
        let store_shape = match *k.at(store) {
            Op::Store { shape, .. } => shape,
            _ => continue,
        };
        // Every load names the store's slot and shape, in the store's own
        // generation, after the store. Anything else is not one resident
        // page and stays for the later passes.
        let generation = &generations[&store];
        let mut ok = true;
        for load in &loads {
            let (load_buffer, load_offset, load_shape) = match *k.at(*load) {
                Op::Load {
                    buffer, offset, shape, ..
                } => (buffer, offset, shape),
                _ => {
                    ok = false;
                    break;
                }
            };
            if load_buffer != *buffer
                || k.const_i32(load_offset) != Some(slot)
                || load_shape != store_shape
                || generations[load] != *generation
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Program order: the store publishes before every consumer reads.
        let mut order: BTreeMap<OpId, usize> = BTreeMap::new();
        for (i, (id, _)) in k.ops().enumerate() {
            order.insert(id, i);
        }
        if loads.iter().any(|load| order[load] < order[&store]) {
            continue;
        }
        out.push(Resident {
            buffer: *buffer,
            slot,
            store,
            loads,
        });
    }
    out.sort_by_key(|r| {
        let mut order: BTreeMap<OpId, usize> = BTreeMap::new();
        for (i, (id, _)) in k.ops().enumerate() {
            order.insert(id, i);
        }
        order[&r.store]
    });
    out
}

/// Deal the private copies: every load but the first gets a buffer of its
/// own, stored from the trip's value right after the trip's store.
fn apply(k: &mut Kernel, plans: &[Resident]) -> Result<(), ttStatus> {
    for plan in plans {
        let (dtype, page, len) = match *k.at(plan.buffer) {
            Op::Cb {
                dtype, page, len, ..
            } => (dtype, page, len),
            _ => {
                return Err(crate::status::internal_bug(
                    "residency: the planned buffer is not a cb",
                ));
            }
        };
        let (src, offset, shape) = match *k.at(plan.store) {
            Op::Store {
                src, offset, shape, ..
            } => (src, offset, shape),
            _ => {
                return Err(crate::status::internal_bug(
                    "residency: the planned store is not a store",
                ));
            }
        };
        let base = k
            .names
            .get(&plan.buffer)
            .cloned()
            .unwrap_or_else(|| format!("cb{}", plan.buffer.0));
        // The decls sit with the original, so every use still follows every
        // declaration.
        let mut decl_at = plan.buffer;
        let mut store_at = plan.store;
        for (i, load) in plan.loads.iter().skip(1).enumerate() {
            let name = format!("{base}.rc{i}");
            let cb = k.insert_after(
                decl_at,
                Op::Cb {
                    dtype,
                    page,
                    len,
                    block: None,
                },
            );
            k.names.insert(cb, name);
            decl_at = cb;
            store_at = k.insert_after(
                store_at,
                Op::Store {
                    src,
                    buffer: cb,
                    offset,
                    shape,
                },
            );
            match &mut k.ops[*load].op {
                Op::Load { buffer, .. } => *buffer = cb,
                _ => {
                    return Err(crate::status::internal_bug(
                        "residency: the planned load is not a load",
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One store and three loads of one page: the resident shape. `%r`
    /// carries the trip's value in (its copy keeps its own counting); `%w`
    /// is published once and read thrice.
    const SHARED: &str = "\
grid 1,1
%n = const i32 4
%pa = param f32 1024
%pc = param f32 1024
%r = buffer f32 32,32
%w = buffer f32 32,32
%o = buffer f32 32,32
%k = loop %n
copy 32,32 %r [0] = %pa [%k]
load 32,32 %x = %r [0]
store 32,32 %w [0] = %x
load 32,32 %a = %w [0]
load 32,32 %b = %w [0]
load 32,32 %c = %w [0]
store 32,32 %o [0] = %a
copy 32,32 %pc [%k] = %o [0]
endloop
";

    /// The loads name different slots: not the resident shape, untouched.
    const SPLIT: &str = "\
grid 1,1
%n = const i32 4
%pa = param f32 1024
%pc = param f32 1024
%r = buffer f32 32,32
%w = buffer f32 32,64
%o = buffer f32 32,32
%k = loop %n
copy 32,32 %r [0] = %pa [%k]
load 32,32 %x = %r [0]
store 32,32 %w [0] = %x
load 32,32 %a = %w [0]
load 32,32 %b = %w [1]
store 32,32 %o [0] = %a
copy 32,32 %pc [%k] = %o [0]
endloop
";

    #[test]
    fn a_page_read_thrice_in_one_trip_gets_private_copies() {
        let mut k = Kernel::parse(SHARED).expect("parses");
        let before = k.ops().count();
        reside(&mut k).expect("resides");
        // Two private buffers and two private stores; the loads are retargeted.
        assert_eq!(k.ops().count(), before + 4, "two decls and two stores");
        let mut cbs = 0;
        for (_, op) in k.ops() {
            if matches!(*op, Op::Cb { .. }) {
                cbs += 1;
            }
        }
        assert_eq!(cbs, 5, "r, w, o and w's two resident copies");
        // Full-compile proof lives on the real body: /tmp/l1.ir (the
        // prefill L1-partials program) passes `sync_cbs`, `lock_dst`,
        // `verify`, lowering, `fuse_bodies`, `licm` and `alloc` with this
        // pass, refusing only in `reg_sync` (see NOTES §53).
    }

    #[test]
    fn different_slots_are_not_the_resident_shape() {
        let mut k = Kernel::parse(SPLIT).expect("parses");
        let before = k.ops().count();
        reside(&mut k).expect("resides");
        assert_eq!(k.ops().count(), before, "untouched");
    }
}

/// One cross-launch resident page: the reader-segment copy that fills it,
/// and its tag slot. The slot is dedicated to this (param page, cb page)
/// pair, so the tag is just filled-vs-empty and no generation counter is
/// needed: weights are immutable during inference, and install-time zeroing
/// makes the first launch miss.
pub struct Persistent {
    /// The copy that fills the resident page from DRAM.
    pub copy: OpId,
    /// The tag word, in the tag cb's page.
    pub slot: u32,
}

/// Cross-launch residency candidates in the segmented kernel: reader-segment
/// copies of one constant page of a read-only param into one constant page
/// of a cb, with a tile unit. A constant page names the same page every
/// trip, so the first fill serves every later trip and every later launch
/// of the same module; a tag word per copy (zeroed at install) records the
/// fill, and the lowering skips the DRAM issue on a hit. Copies sharing one
/// (param page, cb page) share one slot: the first fills and tags, the rest
/// skip. Anything else (dynamic indices, narrow units, written params, other
/// segments) is not this shape and stays a plain copy, which is always
/// correct.
pub fn plan_persistent(
    k: &Kernel,
    cbs: &BTreeMap<OpId, crate::mir::Cb>,
) -> Vec<Persistent> {
    let mut out = Vec::new();
    let mut slots: BTreeMap<(OpId, i32, OpId, i32), u32> = BTreeMap::new();
    let mut segment = 0u32;
    for (id, op) in k.ops() {
        match *op {
            Op::EndReader => segment = 1,
            Op::EndCompute => segment = 2,
            Op::Copy {
                dst,
                src,
                dst_offset,
                src_offset,
                shape: access,
                ..
            } if segment == 0 && cbs.contains_key(&dst) => {
                let param = match *k.at(src) {
                    Op::Param { mutable: false, .. } => src,
                    _ => continue,
                };
                let (Some(cb_page), Some(param_page)) =
                    (k.const_i32(dst_offset), k.const_i32(src_offset))
                else {
                    continue;
                };
                if !matches!(
                    crate::ir::access_shape(access),
                    Ok(crate::ir::RegShape::Tile)
                ) {
                    continue;
                }
                match *k.at(dst) {
                    Op::Cb { dtype, page, .. } => {
                        if !matches!(
                            crate::ir::unit_of(page, dtype),
                            Ok((crate::ir::RegShape::Tile, _, _))
                        ) {
                            continue;
                        }
                    }
                    _ => continue,
                }
                let key = (param, param_page, dst, cb_page);
                let n = slots.len() as u32;
                let slot = *slots.entry(key).or_insert(n);
                out.push(Persistent { copy: id, slot });
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod persistent_tests {
    use super::*;

    /// One constant page of a read-only weight, consumed by the lane path:
    /// the cross-launch resident shape.
    const WEIGHT: &str = "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
load 32,32 %x = %b [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
";

    #[test]
    fn a_const_weight_page_gets_a_tag() {
        let k = Kernel::parse(WEIGHT).expect("parses");
        let m = crate::compile::compile(&k).expect("compiles");
        assert_ne!(m.tag_base, 0, "the eligible copy mints the tag page");
    }

    /// A loop-varying param page is a different page every trip: not
    /// resident, plain copies, no tag page (byte-identical path).
    const STREAMED: &str = "\
grid 1,1
%n = const i32 4
%in = param f32 4096
%out = param f32 4096
%b = buffer f32 32,32
%bo = buffer f32 32,32
%k = loop %n
copy 32,32 %b [0] = %in [%k]
load 32,32 %x = %b [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%k] = %bo [0]
endloop
";

    #[test]
    fn a_dynamic_param_page_stays_plain() {
        let k = Kernel::parse(STREAMED).expect("parses");
        let m = crate::compile::compile(&k).expect("compiles");
        assert_eq!(m.tag_base, 0, "no eligible copy, no tag page");
    }
}
