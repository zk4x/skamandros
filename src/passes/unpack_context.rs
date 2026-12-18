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
///
/// The pass reads the live list (`self.at`/`core_of` over the program's ids)
/// and edits in place — switch and drain ops are inserted before the ops they
/// precede, and a base write is rewritten through `at_mut`.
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
                // (identity op, region end, cfg word, stored?, core)
                let mut writes: Vec<(usize, usize, u16, bool, Core)> = Vec::new();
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
                // Unpack-role counted loops, oriented from the lowering's concrete
                // close sequence: the three consecutive ops `addi index, index, 1;
                // virtbgeu index, limit, end; virtjal zero, top`, whose branch targets
                // name the loop's top and end anchor ops (`addi x0, x0, 0`) in this
                // same unpack stream. As (top anchor index, end anchor index): the body
                // begins at the top anchor the back edge jumps to, so the head reset
                // lands there.
                let mut unpack_loops: Vec<(usize, usize)> = Vec::new();
                let mut unpack_pos: BTreeMap<crate::kernel::OpId, usize> = BTreeMap::new();
                for (i, &id) in ids.iter().enumerate() {
                    if self.core_of(id) == Core::Unpack {
                        unpack_pos.insert(id, i);
                    }
                }
                for (i, &id) in ids.iter().enumerate() {
                    if self.core_of(id) != Core::Unpack {
                        continue;
                    }
                    let Op::Addi { d, s, imm } = *self.at(id) else {
                        continue;
                    };
                    let (Some(next_bgeu), Some(next_jal)) = (ids.get(i + 1).map(|&n| self.at(n)), ids.get(i + 2).map(|&n| self.at(n))) else {
                        continue;
                    };
                    let Op::VirtBgeu { a, target: end_id, .. } = *next_bgeu else {
                        continue;
                    };
                    let Op::VirtJal { d: link, target: top_id } = *next_jal else {
                        continue;
                    };
                    // The close's increment names the index the exit branch tests, and
                    // the back edge discards its link register: the counted loop's
                    // close, the one shape `lower::loops` spells it and nothing else
                    // in the stream does.
                    if s != d || imm != 1 || a != d || link != crate::riscv::reg::ZERO {
                        continue;
                    }
                    let (Some(&top_at), Some(&end_at)) = (unpack_pos.get(&top_id), unpack_pos.get(&end_id)) else {
                        continue;
                    };
                    // Both targets are the loop's anchors: the no-op add the open's
                    // skip and the back edge name, in this same stream.
                    if !matches!(*self.at(ids[top_at]), Op::Addi { d: 0, s: 0, imm: 0 }) || !matches!(*self.at(ids[end_at]), Op::Addi { d: 0, s: 0, imm: 0 }) {
                        continue;
                    }
                    unpack_loops.push((top_at, end_at));
                }
                for k in 3..ids.len() {
                    if let Op::Sw { base, at: 0, .. } = *self.at(ids[k]) {
                        let Op::Li { reg, .. } = *self.at(ids[k - 1]) else {
                            continue;
                        };
                        if reg != base {
                            continue;
                        }
                        let Some(cfg) = word_of(self.at(ids[k - 1])) else {
                            continue;
                        };
                        let end = match ids.get(k + 1).map(|&n| self.at(n)) {
                            Some(Op::Stallwait { block: b, cond: c }) if *b == block::UNPACKER && *c == 1 << 10 => k + 2,
                            _ => k + 1,
                        };
                        writes.push((k - 1, end, cfg, true, self.core_of(ids[k - 1])));
                        continue;
                    }
                    let Op::Wrcfg { input, cfg } = *self.at(ids[k]) else {
                        continue;
                    };
                    if !matches!(ids.get(k + 1).map(|&n| self.at(n)), Some(Op::Nop)) {
                        continue;
                    }
                    if input != crate::passes::encode::BASE_GPR as u8 || !bases.contains(&cfg) {
                        continue;
                    }
                    let staged = matches!(ids.get(k - 3).map(|&n| self.at(n)), Some(Op::SetDmaReg { high: false, .. }))
                        && matches!(ids.get(k - 2).map(|&n| self.at(n)), Some(Op::SetDmaReg { high: true, .. }))
                        && matches!(
                            ids.get(k - 1).map(|&n| self.at(n)),
                            Some(Op::Stallwait { block: b, cond: c })
                                if *b == block::CONFIG && *c == cond::SCALAR_OUTSTANDING
                        );
                    if !staged {
                        continue;
                    }
                    let end = match ids.get(k + 2).map(|&n| self.at(n)) {
                        Some(Op::Stallwait { block: b, cond: c }) if *b == (block::UNPACKER | block::CONFIG) && *c == cond::CONFIG_BUSY => k + 3,
                        _ => k + 2,
                    };
                    writes.push((k, end, cfg, false, self.core_of(ids[k])));
                }
                if writes.is_empty() {
                    return;
                }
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
                for (i, &(_, _, cfg, _, _)) in writes.iter().enumerate() {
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
                for &(loop_at, end_at) in &unpack_loops {
                    if let Some((wi, _)) = writes.iter().enumerate().find(|(_, w)| loop_at < w.0 && w.0 < end_at) {
                        loop_start.insert(loop_at, write_ctx[wi]);
                        reset_write[wi] = true;
                    }
                }
                let mut cursor = 0usize;
                let address_op = |op: &Op| matches!(op, Op::Lw { .. } | Op::Li { .. } | Op::IArith { .. });
                let mut previous: Option<(u16, usize)> = None;
                for (wi, &(identity, end, cfg, stored, core)) in writes.iter().enumerate() {
                    let previous_end = previous.map_or(0, |(_, end)| end);
                    let mut build_start = if stored { identity } else { identity - 3 };
                    while build_start > previous_end && address_op(self.at(ids[build_start - 1])) {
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
                        (previous_end..build_start).rev().find(|&i| matches!(*self.at(ids[i]), Op::SemGet { .. })).map_or(build_start, |i| i + 1)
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
                        let (op_core, op) = (self.core_of(anchor), self.at(anchor).clone());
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
                            if let Some(cfg) = u64::from(value).checked_sub(cfg_base).filter(|at| at % 4 == 0).and_then(|at| u16::try_from(at / 4).ok())
                                && (cfg == bases[0] || cfg == bases[0] + 1)
                            {
                                writing = cfg - bases[0];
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
