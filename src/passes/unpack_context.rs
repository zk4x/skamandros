// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::kernel::{Core, Kernel, Op, Target};

/// Give each unpack tile its own config context, tt-metal's double buffer.
///
/// tt-metal writes **both** operands' base addresses into the current context
/// (`_llk_unpack_configure_addresses_(address_b, address_a, cfg)`,
/// `llk_unpack_AB_matmul.h:379`), issues the tile's `UNPACR` + MOP, and only
/// then flips the context (`switch_config_context`, `cunpack_common.h:163-181`).
/// The two base words are `THCON_SEC{n}_REG3_Base_address` and
/// `..._Base_cntx1_address`, and the `UNPACR` reads the second when its `Set
/// OvrdThreadId` operand (this IR's `multi_context_mode`) is set and the
/// thread's `UNPACK_MISC_CFG_CfgContextOffset` is 1 (ttsim
/// `tensix.cpp:2798-2803, 2893-2897`).
///
/// A tile in the lowering's stream is the pair of base writes whose unpackers
/// differ — A (unpacker 1) then B (unpacker 0) — so the pass groups exactly
/// that pair, writes both into the same context, and switches once at the group
/// head. The pin's drain moves with it: one full `WaitUnpacker` per tile (both
/// units) replaces the per-page drains, because the switch must not overtake
/// the tile's `UNPACR`s. That is tt-metal's per-tile `wait_for_next_context`,
/// expressed with the one wait this ISA/IR has.
///
/// [`crate::encode`] programs both contexts of the unpack config words, so the
/// format a tile's `UNPACR` reads is present whichever context it lands in.
impl Kernel {
    pub fn unpack_context(&mut self) {
        // Test-only control (2026-12-15): SKAM_NO_CTXALT=1 runs every tile in
        // context 0 — the discriminator for the mcast odd-tile zeros.
        if std::env::var_os("SKAM_NO_CTXALT").is_some() {
            return;
        }
        use tt_isa::arch::blackhole::backend::{block, cond};
        use tt_isa::cfg::blackhole::thcon;
        match self.target {
            Target::Quasar => {}
            Target::Blackhole => {
                let bases = [thcon::THCON_SEC0_REG3_Base_address.addr32(), thcon::THCON_SEC1_REG3_Base_address.addr32()];
                let cfg_base = <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE;
                // (region start, identity op, region end, cfg word, stored?, core)
                let mut writes: Vec<(usize, usize, usize, u16, bool, Core)> = Vec::new();
                let mut region_start = 0usize;
                // A base write is one of the lowering's two forms for the unpack role: the
                // scalar store the two-operand matmul path uses (`Li` of the `Config`
                // word's byte address, `Sw` into it — tt-metal's `cfg[...] = address`,
                // `_llk_unpack_configure_addresses_`, `llk_unpack_common.h:366-376`), and
                // the staged `SETDMAREG`/`WRCFG` form the single-base paths use. Both are
                // collected, in stream order, so the context sequence covers either.
                let word_of = |op: &Op| -> Option<u16> {
                    let Op::Li { value, .. } = *op else {
                        return None;
                    };
                    let at = u64::from(value).checked_sub(cfg_base)?;
                    if at % 4 != 0 {
                        return None;
                    }
                    let cfg = u16::try_from(at / 4).ok()?;
                    bases.contains(&cfg).then_some(cfg)
                };
                let ids: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
                let entries = self.snapshot();
                let op_at = |i: usize| -> &Op { &entries[i].1 };
                let entry_at = |i: usize| -> Option<(Core, &Op)> { entries.get(i).map(|(c, o)| (*c, o)) };
                // Unpack-role counted loops, oriented from the lowering's concrete
                // close sequence: the three consecutive ops `addi index, index, 1;
                // virtbgeu index, limit, end; virtjal zero, top`, whose branch targets
                // name the loop's top and end anchor ops (`addi x0, x0, 0`) in this
                // same unpack stream. As (top anchor index, end anchor index, body
                // start index): the body begins at the top anchor the back edge jumps
                // to, so the head reset lands there.
                let mut unpack_loops: Vec<(usize, usize, usize)> = Vec::new();
                let mut unpack_pos: BTreeMap<crate::kernel::OpId, usize> = BTreeMap::new();
                for (i, (core, _)) in entries.iter().enumerate() {
                    if *core == Core::Unpack {
                        unpack_pos.insert(ids[i], i);
                    }
                }
                for (i, (entry_core, _)) in entries.iter().enumerate() {
                    if *entry_core != Core::Unpack {
                        continue;
                    }
                    let Op::Addi { d, s, imm } = op_at(i) else {
                        continue;
                    };
                    let (Some(Op::VirtBgeu { a, target: end_id, .. }), Some(Op::VirtJal { d: link, target: top_id })) =
                        (entry_at(i + 1).map(|e| e.1), entry_at(i + 2).map(|e| e.1))
                    else {
                        continue;
                    };
                    // The close's increment names the index the exit branch tests, and
                    // the back edge discards its link register: the counted loop's
                    // close, the one shape `lower::loops` spells it and nothing else
                    // in the stream does.
                    if *s != *d || *imm != 1 || *a != *d || *link != crate::riscv::reg::ZERO {
                        continue;
                    }
                    let (Some(&top_at), Some(&end_at)) = (unpack_pos.get(top_id), unpack_pos.get(end_id)) else {
                        continue;
                    };
                    // Both targets are the loop's anchors: the no-op add the open's
                    // skip and the back edge name, in this same stream.
                    if !matches!(op_at(top_at), Op::Addi { d: 0, s: 0, imm: 0 }) || !matches!(op_at(end_at), Op::Addi { d: 0, s: 0, imm: 0 }) {
                        continue;
                    }
                    unpack_loops.push((top_at, end_at, top_at));
                }
                for k in 3..entries.len() {
                    if let Op::Sw { base, at: 0, .. } = op_at(k) {
                        let Op::Li { reg, .. } = op_at(k - 1) else {
                            continue;
                        };
                        if reg != base {
                            continue;
                        }
                        let Some(cfg) = word_of(op_at(k - 1)) else {
                            continue;
                        };
                        let end = match entry_at(k + 1).map(|e| e.1) {
                            Some(Op::Stallwait { block: b, cond: c }) if *b == block::UNPACKER && *c == 1 << 10 => k + 2,
                            _ => k + 1,
                        };
                        writes.push((region_start, k - 1, end, cfg, true, entries[k - 1].0));
                        region_start = end;
                        continue;
                    }
                    let Op::Wrcfg { input, cfg } = op_at(k) else {
                        continue;
                    };
                    if !matches!(entry_at(k + 1).map(|e| e.1), Some(Op::Nop)) {
                        continue;
                    }
                    let (input, cfg) = (*input, *cfg);
                    if input != crate::passes::encode::BASE_GPR as u8 || !bases.contains(&cfg) {
                        continue;
                    }
                    let staged = matches!(entry_at(k - 3).map(|e| e.1), Some(Op::SetDmaReg { high: false, .. }))
                        && matches!(entry_at(k - 2).map(|e| e.1), Some(Op::SetDmaReg { high: true, .. }))
                        && matches!(
                            entry_at(k - 1).map(|e| e.1),
                            Some(Op::Stallwait { block: b, cond: c })
                                if *b == block::CONFIG && *c == cond::SCALAR_OUTSTANDING
                        );
                    if !staged {
                        continue;
                    }
                    let end = match entry_at(k + 2).map(|e| e.1) {
                        Some(Op::Stallwait { block: b, cond: c }) if *b == (block::UNPACKER | block::CONFIG) && *c == cond::CONFIG_BUSY => k + 3,
                        _ => k + 2,
                    };
                    writes.push((region_start, k, end, cfg, false, entries[k].0));
                    region_start = end;
                }
                let Some(&(_, _, _, _, _, _)) = writes.first() else {
                    return;
                };
                // Assign each write a context in program order: a unit-1 write followed
                // by a unit-0 write starts a new tile, which flips the ping-pong context
                // (`TT_MOP(..., unp_cfg_context ? 0xff : 0)`, tt-metal
                // `llk_unpack_AB_matmul.h:453`). The assignment is static; a loop body
                // whose last write lands in a different context than its first write
                // must reset to the first write's context on every trip, otherwise a
                // switch inside a nested or inner loop leaks across the back edge and
                // the next trip's first write targets a context the thread word does not
                // select (the spilled-accumulator `k` loop's `unpack u0`).
                let mut write_ctx: Vec<u16> = vec![0; writes.len()];
                let mut next_context = 0u16;
                let mut previous_cfg: Option<u16> = None;
                for (i, &(_, _, _, cfg, _, _)) in writes.iter().enumerate() {
                    if previous_cfg.is_some_and(|previous| previous == bases[1] && cfg == bases[0]) {
                        next_context ^= 1;
                    }
                    write_ctx[i] = next_context;
                    previous_cfg = Some(cfg);
                }
                // The first write in each loop body fixes the context that body starts
                // in on every trip. Mark it so the loop head emits the reset switch and
                // the linear switch below does not duplicate it. (A parity skip based on
                // first/last write contexts was tried 2026-12-15 and reverted the same
                // day: nested-loop resets change the dynamically selected context
                // without any write, so static first/last equality does not imply the
                // back edge restores parity — `a_spilled_accumulator_keeps_the_whole_k_sum`
                // and `sum_row_of_a_nested_fold_packs_every_key` both went red.)
                let mut loop_start: BTreeMap<usize, u16> = BTreeMap::new();
                let mut reset_write = vec![false; writes.len()];
                for &(loop_at, end_at, body_start) in &unpack_loops {
                    if let Some((wi, _)) = writes.iter().enumerate().find(|(_, w)| loop_at < w.1 && w.1 < end_at) {
                        loop_start.insert(body_start, write_ctx[wi]);
                        reset_write[wi] = true;
                    }
                }
                let mut cursor = 0usize;
                let address_op = |op: &Op| matches!(op, Op::Lw { .. } | Op::Li { .. } | Op::IArith { .. });
                let mut previous: Option<(u16, usize)> = None;
                for (wi, &(_, identity, end, cfg, stored, core)) in writes.iter().enumerate() {
                    let previous_end = previous.map_or(0, |(_, end)| end);
                    let mut build_start = if stored { identity } else { identity - 3 };
                    while build_start > previous_end && address_op(op_at(build_start - 1)) {
                        build_start -= 1;
                    }
                    let this_context = write_ctx[wi];
                    let new_tile = wi > 0 && write_ctx[wi] != write_ctx[wi - 1];
                    // tt-metal's `switch_config_context` is the call's **last** statement,
                    // after `t6_semaphore_get` (`llk_unpack_AB_matmul.h:421-427`): the
                    // switch lands immediately after the previous call's `SEMGET`, never
                    // at the head of this one's address build. It is an op of the same
                    // core as the base write, because that call's `SEMGET` is in that
                    // core's stream.
                    let switch_at = if new_tile && !reset_write[wi] {
                        (previous_end..build_start).rev().find(|&i| matches!(op_at(i), Op::SemGet { .. })).map_or(build_start, |i| i + 1)
                    } else {
                        usize::MAX
                    };
                    while cursor < end {
                        let anchor = ids[cursor];
                        if cursor == switch_at {
                            self.insert_op_before(
                                anchor,
                                core,
                                Op::thread_word(
                                    tt_isa::cfg::blackhole::thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32(),
                                    if this_context == 0 { 0x0000 } else { 0x0101 },
                                ),
                            );
                            // Fence the switch's landing before the address build it
                            // precedes, as at the loop head: silicon lands SETC16
                            // config writes over cycles ttsim does not model, and the
                            // next tile's unpacks read the stale context (bf8 odd
                            // pages, card datum 2026-12-15).
                            self.insert_op_before(anchor, core, Op::stallwait(block::UNPACKER, 1 << 10));
                        }
                        let (op_core, op) = (entries[cursor].0, entries[cursor].1.clone());
                        let is_unpack_loop = op_core == Core::Unpack && loop_start.contains_key(&cursor);
                        if cursor == identity {
                            let new_op = if stored {
                                match op {
                                    Op::Li { reg, value } => Op::li(reg, value + 4 * u32::from(this_context)),
                                    other => other,
                                }
                            } else {
                                Op::wrcfg(crate::passes::encode::BASE_GPR as u8, cfg + this_context)
                            };
                            *self.at_mut(anchor) = new_op;
                        }
                        cursor += 1;
                        if is_unpack_loop {
                            if let Some(&start_ctx) = loop_start.get(&(cursor - 1)) {
                                // The reset switches the context both unpackers read. tt-metal
                                // switches only after `t6_semaphore_get`, which bounds the
                                // contexts still in flight; a loop-head reset has no SemGet
                                // before it, so drain both unpackers first — otherwise the
                                // switch can overtake the previous trip's last MOP on silicon
                                // (ttsim executes each UNPACR atomically and cannot model the
                                // overtake). The bf8 two-by-four card failure (2026-12-15).
                                let anchor = ids[cursor];
                                for unit in [0u8, 1u8] {
                                    self.insert_op_before(anchor, Core::Unpack, Op::WaitUnpacker { unit });
                                }
                                self.insert_op_before(
                                    anchor,
                                    Core::Unpack,
                                    Op::thread_word(
                                        tt_isa::cfg::blackhole::thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32(),
                                        if start_ctx == 0 { 0x0000 } else { 0x0101 },
                                    ),
                                );
                                // The switch lands in the unpackers' config over
                                // cycles the simulator does not model (it executes
                                // the SETC16 in FIFO order): fence it with the same
                                // STALLWAIT(STALL_UNPACK, TRISC_CFG) tt-metal puts
                                // after its base stores, or the trip's first unpacks
                                // can read the previous context on silicon (loop
                                // trip 2 wrong, sim exact — card datum 2026-12-15).
                                self.insert_op_before(anchor, Core::Unpack, Op::stallwait(block::UNPACKER, 1 << 10));
                            }
                        }
                    }
                    previous = Some((cfg, end));
                }
                let _ = cursor;
                let mut writing = 0u16;
                let live: Vec<crate::kernel::OpId> = self.ops().map(|(id, _)| id).collect();
                for id in live {
                    let op = self.at_mut(id);
                    match *op {
                        Op::Li { value, .. } => {
                            if let Some(at) = u64::from(value).checked_sub(cfg_base) {
                                if at % 4 == 0 {
                                    if let Ok(cfg) = u16::try_from(at / 4) {
                                        if cfg == bases[0] || cfg == bases[0] + 1 {
                                            writing = cfg - bases[0];
                                        }
                                    }
                                }
                            }
                        }
                        Op::Wrcfg { cfg, .. } => {
                            if cfg == bases[0] || cfg == bases[0] + 1 {
                                writing = cfg - bases[0];
                            }
                        }
                        Op::Mop { template: 0, ref mut mask_lo, .. } => {
                            *mask_lo = if writing == 0 { 0 } else { 0xff };
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}
