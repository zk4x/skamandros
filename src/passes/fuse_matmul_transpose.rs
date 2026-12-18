// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! `fuse_matmul_transpose`: a `transpose` in front of a `matmul` becomes the
//! Matrix Unit's own transposed operand, so no transposed tile is materialised.
//!
//! The hardware has exactly one transpose on the matmul path: tt-metal's
//! `matmul_init` `transpose`, which `_llk_unpack_AB_matmul_init_` turns into
//! `THCON_SEC0_REG2_Haloize_mode` (`llk_unpack_AB_matmul.h:225,241,261`) — the
//! unpacker's within-face 16x16 transpose while it fills `SrcA`, which is the
//! **second** operand (in1 = `b`; "in0 - loaded to SrcB, in1 - loaded to SrcA",
//! `llk_math_matmul.h:381-385`). The face half of a 32x32 transpose is the face
//! selection at unpack (`llk_math_matmul.h:384`: "if in1 is transposed then
//! faces 1&2 need to be swapped during read"). There is no matching path for
//! the first operand: unpacker 1 (`SrcB`) has no transpose, so `%t` in the `a`
//! position is not fused and stays a `transpose` for the standalone lowering
//! (whose `f32` arm is still `TT_TODO_TRANSPOSE`).
//!
//! The rewrite is exact: it fires only when the transpose's value is read by
//! exactly one op — the matmul itself, or the `cast` that feeds it — and then
//! renames `b` to the transpose's source (or points the cast that is `b` at it)
//! and sets `b_transpose`. The page the matmul already needed is the one the
//! unpacker reads; the page the transpose's result would have been staged in is
//! never minted, because this pass runs before the lowering that would mint it.
//!
//! A matmul operand must be `tf32` or `bf16` (`Kernel::check`'s matmul rule),
//! and a `transpose` refuses `tf32` (it is a lane/`DstId` value), so the 32-bit
//! spelling of `q @ kᵀ` is `%kt = transpose %k` on the `f32` page followed by
//! `%t = cast %kt to tf32`. The transpose therefore sits *behind* an alias, and
//! this pass follows it: it drops the transpose, points the cast at the
//! transpose's source, and sets `b_transpose` on the matmul. The cast stays the
//! matmul's operand, so its declared `tf32` type is unchanged. That cast is a
//! type-level alias (`crate::dtype::tf32_cast_is_alias`, `lower::owner` follows it): it
//! emits no instruction, and the value is the `f32` page whose bits the
//! unpacker truncates to ten mantissa bits on the `Src` path. Dropping it would
//! keep the same bits but type the matmul's operand `f32`, which the verifier
//! refuses and the encoder has no `Src` format for, so the fused operand keeps
//! the cast and the truncation it stands for.
//!
//! Precision: the `Src` path converts an `f32` operand to tf32
//! (`encode::src_unpack_config`, tt-metal's unpack format conversion), with or
//! without the transpose. The transpose itself is a permutation — the
//! unpacker's within-face transposition and face swap (`llk_unpack_AB_matmul.h`)
//! — and the tf32 truncation is elementwise, so truncating the permuted words
//! is the same as permuting the truncated ones. A `bf16` operand is transposed
//! bit-exactly.
//!
//! The rewrite fires only when the operand value (the cast, when present) and
//! the transpose both have exactly one reader: a second use of either is left
//! alone (`matmul %acc %t %t` counts two).
//!
//! The pass runs on the virtual kernel, before the movers and before the
//! lowering stages a computed operand: a fused operand must not have a staging
//! page minted for it. The rewrite is in place — the matmul and the alias cast
//! are rewritten through `at_mut` and the dead transpose is unlinked — so every
//! surviving value keeps its id.

use std::collections::BTreeMap;

use crate::kernel::{Kernel, OpId};
use crate::op::Op;
use crate::status::ttStatus;

/// Rewrite every `matmul` whose `b` is a single-use `transpose` — or the
/// single-use `tf32` alias of one — into a `matmulT` naming the transpose's
/// source, dropping the `transpose`.
///
/// The alias form keeps its `cast`: the matmul's operands must parse as `tf32`
/// or `bf16`, so the operand value is retargeted at the transpose's source
/// rather than removed. That cast emits no instruction (`tf32` is a type-level
/// alias), so the `matmulT` reads the source page's own bits.
///
/// The pass runs on the virtual kernel, before the movers and before the
/// lowering stages a computed operand: a fused operand must not have a staging
/// page minted for it.
impl Kernel {
    pub fn fuse_matmul_transpose(&mut self) -> Result<(), ttStatus> {
        // Every parameter occurrence, so "the transpose has no other use" is one
        // count over the whole program and not a walk that can miss an operand.
        let mut uses: BTreeMap<OpId, u32> = BTreeMap::new();
        for (_, op) in self.ops() {
            for value in op.parameters() {
                *uses.entry(value).or_insert(0) += 1;
            }
        }
        let mut at = self.head;
        while !at.is_null() {
            let next = self.ops[at].next;
            if let Op::Matmul { b, b_transpose: false, .. } = *self.at(at) {
                self.fuse_matmul(at, b, &uses)?;
            }
            at = next;
        }
        Ok(())
    }

    /// One matmul whose `b` is a single-use transpose — or a single-use `tf32`
    /// alias of one: the matmul names the transpose's source (or the alias cast
    /// is retargeted at it), `b_transpose` is set, and the dead transpose is
    /// unlinked. Any transpose with another reader is left alone.
    fn fuse_matmul(&mut self, at: OpId, b: OpId, uses: &BTreeMap<OpId, u32>) -> Result<(), ttStatus> {
        // `b = transpose %x`: the matmul names `%x` itself.
        if let Op::Transpose { src } = *self.at(b) {
            // The one occurrence must be this matmul's `b`; a second reader (the
            // same op reading `%t` twice included) leaves the transpose alone.
            if uses.get(&b).copied() != Some(1) {
                return Ok(());
            }
            let Op::Matmul { b: named, b_transpose, .. } = self.at_mut(at) else {
                return Err(crate::status::internal_bug("fuse_matmul_transpose: a rewritten value is not a matmul"));
            };
            *named = src;
            *b_transpose = true;
            self.unlink(b);
            return Ok(());
        }
        // `b = cast (transpose %x) to tf32`: the cast is a type-level alias, so
        // the transposed value is the source's page. The cast stays `b` — the
        // matmul's operand must parse as `tf32` — and is pointed at `%x`.
        let Op::Cast { src: t, dtype } = *self.at(b) else {
            return Ok(());
        };
        if !crate::dtype::tf32_cast_is_alias(self.dtype(t), dtype) {
            return Ok(());
        }
        let Op::Transpose { src } = *self.at(t) else {
            return Ok(());
        };
        // Both the operand and the transpose must have this one reader each.
        if uses.get(&b).copied() != Some(1) || uses.get(&t).copied() != Some(1) {
            return Ok(());
        }
        let Op::Cast { src: cast_src, .. } = self.at_mut(b) else {
            return Err(crate::status::internal_bug("fuse_matmul_transpose: a retargeted value is not a cast"));
        };
        *cast_src = src;
        let Op::Matmul { b_transpose, .. } = self.at_mut(at) else {
            return Err(crate::status::internal_bug("fuse_matmul_transpose: a rewritten value is not a matmul"));
        };
        *b_transpose = true;
        self.unlink(t);
        Ok(())
    }
}
