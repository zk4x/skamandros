// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `unroll`: a `loop ... unroll` body written out at compile time.
//!
//! A walk whose page indices have to be constants -- the cb circular-buffer operation reads
//! the pages off the accesses (`sync_cbs`) -- is then one line per copy in the
//! program, not one line per trip: the program states the shape (`obh x kb`
//! tiles, `nisub x njsub` subblocks) and the loop says how it is walked, and
//! this pass writes the walk out, folding the induction variable into every
//! offset. `Kernel::const_i32` folds the arithmetic that substitution leaves
//! behind, so the lowered program is the one the text would have spelled out.
//!
//! A bound that does not fold to a non-negative constant is refused
//! ([`ttStatus::TT_ERROR_LOOP_BOUND_SYMBOLIC`]): a run-time trip count cannot
//! be written out. A zero-trip loop removes its loop marker, body and
//! `endloop`; an unroll loop must have a non-empty body.
//!
//! The walk is in place on the existing op list from tail to head, so nested
//! unroll loops are already written out before the enclosing loop copies its
//! body; a nesting-depth count finds the matching `endloop` for any inner
//! loop that remains. The loop op becomes trip 0's `Const(0)`; each later trip inserts its
//! `Const(trip)` and one copy of every original body op before `endloop`,
//! remapping only ids the loop defines (its induction value and body-local
//! ops) and leaving values defined outside the loop shared. `endloop` is then
//! unlinked.
//!
//! The pass runs on the unified IR before `unfold`.

use std::collections::BTreeMap;

use crate::dtype::INDEX;
use crate::kernel::{Kernel, OpKind};
use crate::op::Op;
use crate::status::ttStatus;

/// Write every `loop ... unroll` body out in place, one copy per trip, walking
/// from the tail so inner unroll loops are expanded before outer ones copy them.
impl Kernel {
    pub fn unroll(&mut self) -> Result<(), ttStatus> {
        let mut at = self.tail;
        while !at.is_null() {
            let prev = self.ops[at].prev;
            if let Op::VirtLoop { bound, unroll: true } = *self.at(at) {
                let Some(trips) = self.const_i32(bound).filter(|&trips| trips >= 0) else {
                    eprintln!("libskamandros: loop {at} bound {bound} does not fold to a non-negative constant");
                    return Err(ttStatus::TT_ERROR_LOOP_BOUND_SYMBOLIC);
                };
                let (mut end, mut depth) = (at, 1i32);
                while depth > 0 {
                    end = self.ops[end].next;
                    depth += matches!(*self.at(end), Op::VirtLoop { .. }) as i32 - matches!(*self.at(end), Op::VirtEndLoop) as i32;
                }
                if trips == 0 {
                    let after = self.ops[end].next;
                    let mut cur = at;
                    while cur != after {
                        let next = self.ops[cur].next;
                        self.unlink(cur);
                        cur = next;
                    }
                    at = prev;
                    continue;
                }
                *self.at_mut(at) = Op::const_op(INDEX, 0);
                let last = self.ops[end].prev;
                assert_ne!(last, at, "loop {at} has an empty body");
                for trip in 1..trips {
                    let value = self.insert_op_before(end, OpKind::Virtual, Op::const_op(INDEX, trip as u32));
                    let mut map = BTreeMap::from([(at, value)]);
                    let mut cur = self.ops[at].next;
                    loop {
                        let mut op = self.at(cur).clone();
                        op.parameters_mut().for_each(|param| *param = map.get(param).copied().unwrap_or(*param));
                        let new = self.insert_op_before(end, OpKind::Virtual, op);
                        map.insert(cur, new);
                        if cur == last {
                            break;
                        }
                        cur = self.ops[cur].next;
                    }
                }
                self.unlink(end);
            }
            at = prev;
        }
        Ok(())
    }
}
