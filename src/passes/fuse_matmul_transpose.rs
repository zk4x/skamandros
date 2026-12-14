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
//! and a `transpose` refuses `tf32` (it is a lane/`Dst` value), so the 32-bit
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

use crate::dtype;
use std::collections::{BTreeMap, BTreeSet};

use crate::kernel::{Kernel, OpId, OpKind};
use crate::op::Op;
use crate::parse::{self};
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
        let out = fuse_matmul_transpose_of(self)?;
        *self = out;
        Ok(())
    }
}
fn fuse_matmul_transpose_of(k: &Kernel) -> Result<Kernel, ttStatus> {
    // Every parameter occurrence, so "the transpose has no other use" is one
    // count over the whole program and not a walk that can miss an operand.
    let mut uses: BTreeMap<OpId, u32> = BTreeMap::new();
    for (_, op) in k.ops() {
        for value in op.parameters() {
            *uses.entry(value).or_insert(0) += 1;
        }
    }
    // The matmul to rewrite and the operand it should name: a direct transpose
    // renames `b` to the transpose's source, while a transpose behind a `tf32`
    // alias keeps the cast as `b` (retargeted at the source) so the matmul's
    // operand stays typed `tf32`. One entry per transposed occurrence; `drop`
    // is the transposes that no longer have a reader.
    let mut fused: BTreeMap<OpId, OpId> = BTreeMap::new();
    let mut drop: BTreeSet<OpId> = BTreeSet::new();
    let mut retarget: BTreeMap<OpId, OpId> = BTreeMap::new();
    for (id, op) in k.ops() {
        let Op::Matmul {
            b,
            b_transpose: false,
            ..
        } = *op
        else {
            continue;
        };
        // `b = transpose %x`: the matmul names `%x` itself.
        if let Op::Transpose { src } = *k.at(b) {
            // The one occurrence must be this matmul's `b`; a second reader (the
            // same op reading `%t` twice included) leaves the transpose alone.
            if uses.get(&b).copied() != Some(1) {
                continue;
            }
            fused.insert(id, src);
            drop.insert(b);
            continue;
        }
        // `b = cast (transpose %x) to tf32`: the cast is a type-level alias, so
        // the transposed value is the source's page. The cast stays `b` — the
        // matmul's operand must parse as `tf32` — and is pointed at `%x`.
        let Op::Cast { src: t, dtype } = *k.at(b) else {
            continue;
        };
        if !crate::dtype::tf32_cast_is_alias(k.dtype(t), dtype) {
            continue;
        }
        let Op::Transpose { src } = *k.at(t) else {
            continue;
        };
        // Both the operand and the transpose must have this one reader each.
        if uses.get(&b).copied() != Some(1) || uses.get(&t).copied() != Some(1) {
            continue;
        }
        fused.insert(id, b);
        drop.insert(t);
        retarget.insert(b, src);
    }
    if fused.is_empty() {
        return Ok(k.clone());
    }
    let mut out = Kernel::default();
    out.shapes = k.shapes.clone();
    let mut map: BTreeMap<OpId, OpId> = BTreeMap::new();
    for (id, op) in k.ops() {
        if drop.contains(&id) {
            // Its only reader is the cast or the matmul rewritten below, which
            // now names the transpose's source directly.
            continue;
        }
        let mut op = op.clone();
        if let Some(src) = retarget.get(&id) {
            let Op::Cast { src: at, .. } = &mut op else {
                return Err(crate::status::internal_bug(
                    "fuse_matmul_transpose: a retargeted value is not a cast",
                ));
            };
            *at = *src;
        }
        if let Some(b) = fused.get(&id) {
            let Op::Matmul {
                b: named,
                b_transpose,
                ..
            } = &mut op
            else {
                return Err(crate::status::internal_bug(
                    "fuse_matmul_transpose: a rewritten value is not a matmul",
                ));
            };
            *named = *b;
            *b_transpose = true;
        }
        dtype::renumber(&mut op, &map)?;
        let new = out.push_id(OpKind::Virtual, op);
        if let Some(name) = k.names.get(&id) {
            out.names.insert(new, name.clone());
        }
        map.insert(id, new);
    }
    out.renumber_shapes(&map)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FUSED: &str = "\
grid 1,1
%pq = param bf16 1024
%pk = param bf16 1024
%pout = param bf16 1024
%bq = buffer bf16 32,32
%bk = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc bf16 32,32
%zero = const bf16 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
store 32,32 %acc = %zero
matmul %acc %q %kt
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";

    /// The rewrite fires, the transpose is gone, and the matmul names its
    /// source with the flag set.
    #[test]
    fn a_single_use_transpose_becomes_the_matmul_flag() {
        let k = Kernel::parse(FUSED).expect("the program parses");
        let out = fuse_matmul_transpose_of(&k).expect("the rewrite runs");
        assert_eq!(out.len(), k.len() - 1, "one op fewer");
        assert!(
            !out.ops().any(|(_, op)| matches!(op, Op::Transpose { .. })),
            "the transpose is gone"
        );
        let (_, matmul) = out
            .ops()
            .find(|(_, op)| matches!(op, Op::Matmul { .. }))
            .expect("the matmul stays");
        let Op::Matmul {
            b,
            b_transpose: true,
            ..
        } = *matmul
        else {
            panic!("the matmul carries the flag: {matmul:?}");
        };
        assert_eq!(
            out.names.get(&b).map(String::as_str),
            Some("k"),
            "the matmul names the transpose's source"
        );
        out.verify().expect("the rewritten program verifies");
    }

    /// The rewrite removes the page the transpose's result would have been
    /// staged in: the fused matmul reads the page it already needed, so the
    /// machine kernel has one cb fewer than the explicit form's. The 16-bit
    /// form is the one whose standalone transpose lowers on every target, and
    /// its staging page is the same page the fused form does not mint.
    #[test]
    fn a_fused_matmul_transpose_mints_no_page_for_the_transpose() {
        const FUSED_BF16: &str = "\
grid 1,1
%pq = param bf16 1024
%pk = param bf16 1024
%pout = param bf16 1024
%bq = buffer bf16 32,32
%bk = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc bf16 32,32
%zero = const bf16 0
copy 32,32 %bq [0] = %pq [0]
copy 32,32 %bk [0] = %pk [0]
load 32,32 %q = %bq [0]
load 32,32 %k = %bk [0]
%kt = transpose %k
store 32,32 %acc = %zero
matmul %acc %q %kt
store 32,32 %bo [0] = %acc
copy 32,32 %pout [0] = %bo [0]
";
        let explicit = Kernel::parse(FUSED_BF16).expect("the program parses");
        let fused = fuse_matmul_transpose_of(&explicit).expect("the rewrite runs");
        let mut explicit = explicit;
        explicit.add_movers().expect("the explicit program stages");
        explicit.lower().expect("the explicit program lowers");
        let mut fused = fused;
        fused.add_movers().expect("the fused program stages");
        fused.lower().expect("the fused program lowers");
        assert_eq!(
            fused.cbs.iter().count() + 1,
            explicit.cbs.iter().count(),
            "the transposed tile's staging page is gone"
        );
    }

    /// A second reader keeps the transpose: the rewrite must not fire.
    #[test]
    fn a_second_reader_keeps_the_transpose() {
        let text = FUSED
            .replace(
                "%bo = buffer bf16 32,32",
                "%bo = buffer bf16 32,32\n%bt = buffer bf16 32,32",
            )
            .replace(
                "matmul %acc %q %kt",
                "store 32,32 %bt [0] = %kt\nmatmul %acc %q %kt",
            );
        let k = Kernel::parse(&text).expect("the program parses");
        let out = fuse_matmul_transpose_of(&k).expect("the rewrite runs");
        assert_eq!(out.len(), k.len(), "nothing is dropped");
        assert_eq!(
            out.ops()
                .filter(|(_, op)| matches!(op, Op::Matmul { .. }))
                .count(),
            1
        );
        out.verify().expect("the program still verifies");
    }

    /// Two occurrences in the same matmul (`%t` as both operands) count as two
    /// readers, so the transpose stays.
    #[test]
    fn the_same_value_twice_is_a_second_use() {
        let text = FUSED.replace("matmul %acc %q %kt", "matmul %acc %kt %kt");
        let k = Kernel::parse(&text).expect("the program parses");
        let out = fuse_matmul_transpose_of(&k).expect("the rewrite runs");
        assert_eq!(out.len(), k.len(), "nothing is dropped");
    }
}
