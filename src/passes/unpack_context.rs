// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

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
        use tt_isa::arch::blackhole::backend::{block, cond};
        use tt_isa::cfg::blackhole::thcon;
        if self.target != Target::Blackhole {
            return;
        }
        let bases = [
            thcon::THCON_SEC0_REG3_Base_address.addr32(),
            thcon::THCON_SEC1_REG3_Base_address.addr32(),
        ];
        let cfg_base = <tt_isa::arch::blackhole::Blackhole as tt_isa::arch::Arch>::TENSIX_CFG_BASE;
        // (region start, identity op, region end, cfg word, stored?)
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
        for k in 3..self.len() {
            if let Op::Sw { base, at: 0, .. } = self.op_at(k) {
                let Op::Li { reg, .. } = self.op_at(k - 1) else {
                    continue;
                };
                if reg != base {
                    continue;
                }
                let Some(cfg) = word_of(&self.op_at(k - 1)) else {
                    continue;
                };
                let end = match self.entry_at(k + 1).map(|e| e.1) {
                    Some(Op::Stallwait { block: b, cond: c }) if b == block::UNPACKER && c == 1 << 10 => k + 2,
                    _ => k + 1,
                };
                writes.push((region_start, k - 1, end, cfg, true, self.core_at(k - 1)));
                region_start = end;
                continue;
            }
            let (Op::Wrcfg { input, cfg }, true) = (self.op_at(k), matches!(self.entry_at(k + 1).map(|e| e.1), Some(Op::Nop)))
            else {
                continue;
            };
            if input != crate::passes::encode::BASE_GPR as u8 || !bases.contains(&cfg) {
                continue;
            }
            let staged = matches!(self.entry_at(k - 3).map(|e| e.1), Some(Op::SetDmaReg { high: false, .. }))
                && matches!(self.entry_at(k - 2).map(|e| e.1), Some(Op::SetDmaReg { high: true, .. }))
                && matches!(
                    self.entry_at(k - 1).map(|e| e.1),
                    Some(Op::Stallwait { block: b, cond: c })
                        if b == block::CONFIG && c == cond::SCALAR_OUTSTANDING
                );
            if !staged {
                continue;
            }
            let end = match self.entry_at(k + 2).map(|e| e.1) {
                Some(Op::Stallwait { block: b, cond: c }) if b == block::UNPACKER | block::CONFIG && c == cond::CONFIG_BUSY => {
                    k + 3
                }
                _ => k + 2,
            };
            writes.push((region_start, k, end, cfg, false, self.core_at(k)));
            region_start = end;
        }
        let Some(&(_, _, _, _, _, _)) = writes.first() else {
            return;
        };
        let mut out: Vec<(Core, Op)> = Vec::with_capacity(self.len() + writes.len());
        let mut context = 0u16;
        let mut cursor = 0usize;
        let address_op = |op: &Op| matches!(op, Op::Lw { .. } | Op::Li { .. } | Op::IArith { .. });
        let mut previous: Option<(u16, usize)> = None;
        for &(_, identity, end, cfg, stored, core) in writes.iter() {
            let previous_end = previous.map_or(0, |(_, end)| end);
            let mut build_start = if stored { identity } else { identity - 3 };
            while build_start > previous_end && address_op(&self.op_at(build_start - 1)) {
                build_start -= 1;
            }
            // A *tile* is the pair of base writes whose unpackers differ: A on
            // unpacker 1 then B on unpacker 0, both into the context current when
            // the call starts (the doc above). The context flips at the head of a
            // tile — a unit-1 write that follows a unit-0 write — and nowhere
            // else. A body whose two operands both go to unpacker 0 (the SFPU
            // path's x then c) is not a tile: flipping between them filled the
            // next trip's first write with the context the previous trip's second
            // write owned, so every trip after the first unpacked c's base for x
            // (`NOTES.md`, "the x unpack reads the c config context").
            let new_tile = previous.is_some_and(|(previous_cfg, _)| previous_cfg == bases[0] && cfg == bases[1]);
            if new_tile {
                context ^= 1;
            }
            // tt-metal's `switch_config_context` is the call's **last** statement,
            // after `t6_semaphore_get` (`llk_unpack_AB_matmul.h:421-427`): the
            // switch lands immediately after the previous call's `SEMGET`, never
            // at the head of this one's address build. It is an op of the same
            // core as the base write, because that call's `SEMGET` is in that
            // core's stream.
            let switch_at = (previous_end..build_start)
                .rev()
                .find(|&i| matches!(self.op_at(i), Op::SemGet { .. }))
                .map_or(build_start, |i| i + 1);
            while cursor < end {
                // The first call needs no switch: the kernel startup leaves
                // context 0 selected (`SETC16 41,0`, the reference's word 6), and
                // tt-metal's `switch_config_context` only ever runs at the end of
                // a call.
                if new_tile && cursor == switch_at {
                    out.push((
                        core,
                        Op::thread_word(
                            tt_isa::cfg::blackhole::thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32(),
                            if context == 0 { 0x0000 } else { 0x0101 },
                        ),
                    ));
                }
                let (core, op) = (self.core_at(cursor), self.op_at(cursor));
                let op = if cursor == identity {
                    if stored {
                        match op {
                            Op::Li { reg, value } => Op::li(reg, value + 4 * u32::from(context)),
                            other => other,
                        }
                    } else {
                        Op::wrcfg(crate::passes::encode::BASE_GPR as u8, cfg + context)
                    }
                } else {
                    op
                };
                out.push((core, op));
                cursor += 1;
            }
            previous = Some((cfg, end));
        }
        out.extend(self.tail_from(cursor));
        let mut writing = 0u16;
        for (_, op) in out.iter_mut() {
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
        self.set_ops(out);
    }
}
