// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The IR as a program format: the text form is the contract, and it is the
//! only form.

use crate::compile;
use crate::compile::ParamKind;
use crate::ir::{DType, Kernel, Op, RegShape};
use crate::status::ttStatus;

/// The unified program: no reader/compute/writer segments, no unpack/pack, no
/// buffer layouts, no circular-buffer operations. Parameters and buffers are
/// mutable names; values are SSA; a shape term is a literal or a value; the
/// grid is as symbolic as a shape; index math has the full basic op set; and
/// `store_to`/`copy_to` put the destination first.
#[test]
fn the_unified_program_round_trips() {
    const PROGRAM: &str = "\
grid 4,6
%p0 = param bf16 1024,132,453
%p1 = param bf16 1024,232
%b0 = buffer bf16 32,64
%len = const i32 32
%two = const i32 2
%half = const f32 0.5
%i = loop %len
%i0 = mul %i %two
%i1 = add %i0 %two
%i2 = sub %i1 %two
%i3 = div %i2 %two
%i4 = mod %i3 %two
%i5 = bitshiftright %i4 %two
%i6 = bitshiftleft %i5 %two
%ic = cmplt %i6 %two
%is = sel %ic %i6 %two
copy 32,32 %b0 [0] = %p0 [%i6]
load 32,32 %x = %b0 [0]
%xf = cast %x to f32
%y = neg %xf
%z = mul %y %half
%w = abs %z
%c = cast %w to bf16
store 32,32 %b0 [0] = %c
copy 32,32 %p1 [%i6] = %b0 [0]
endloop
load 32,32 %a = %b0 [1]
load 32,32 %b = %b0 [0]
%m = acc f32 32,32
matmul %m %a %b
";

    let k = Kernel::parse(PROGRAM).unwrap_or_else(|e| panic!("the unified program parses: {e}"));
    // The literal dims, the shapes and the interned indices are ops of their
    // own now, so the count is the program's plus what the text form implies.
    assert_eq!(k.len(), 46, "every op of the unified program");

    // Symbolic grid and symbolic parameter dims, with the grid after the values
    // it reads: a scalar parameter is a rank-0 shape.
    const SYMBOLIC: &str = "\
%d = param i32 0
%x = param bf16 1024,%d
grid %d,8
";

    let k = Kernel::parse(SYMBOLIC).unwrap_or_else(|e| panic!("the symbolic program parses: {e}"));
    // The literal dim, the shape and the grid's two terms are ops of their own.
    assert_eq!(
        k.len(),
        6,
        "the scalar param, the tensor param and the grid"
    );
}

#[test]
fn a_buffer_shape_that_is_not_one_or_a_multiple_of_32_is_refused() {
    for shape in ["33,32", "32,33", "16,32"] {
        let text = format!("%x = buffer f32 {shape}\ngrid 1,1\n");
        let err = Kernel::parse(&text).expect_err(shape);
        assert_eq!(err, ttStatus::TT_ERROR_BUFFER_SHAPE, "{shape}");
    }
    // A buffer is always two-dimensional and always constant.
    for shape in ["32", "32,%d"] {
        let text = format!("%d = const i32 4\n%x = buffer f32 {shape}\ngrid 1,1\n");
        assert!(
            Kernel::parse(&text).is_err(),
            "{shape} is not a buffer shape"
        );
    }
}

#[test]
fn a_zero_dimension_is_not_the_way_to_write_a_tensor() {
    let text = "%p = param f32 0,32\ngrid 1,1\n";
    let err = Kernel::parse(text).expect_err("a zero in a dimension list");
    assert_eq!(err, ttStatus::TT_ERROR_ZERO_DIMENSION);
}

#[test]
fn an_f32_accumulator_stores_to_a_bf16_page() {
    // The model's accumulators are f32 and its activations bf16.  The packer
    // converts the 32-bit Dst element to the bf16 page
    // (`encode::pack_config`: "in 32-bit mode it reads a 32-bit one and
    // converts"), so the store is a pack, not a lane cast.
    const PROGRAM: &str = "\
grid 1,1
%pa = param bf16 1024
%pc = param bf16 1024
%ba = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc f32 32,32
%zero = const f32 0
copy 32,32 %ba [0] = %pa [0]
store 32,32 %acc = %zero
store 32,32 %bo [0] = %acc
copy 32,32 %pc [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("an f32 accumulator into a bf16 page parses");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("the f32 -> bf16 pack lowers");
}

/// `store ... += %acc` is the packer's L1 accumulate (tt-metal's
/// `packer_l1_acc`): the pack adds the `Dst` value into the page that is
/// already in L1 instead of overwriting it. The page must have been published
/// first -- the overwrite next to it is what the balance counts -- and only an
/// accumulator is a defined value for it.
#[test]
fn an_accumulating_store_packs_into_the_page() {
    const PROGRAM: &str = "\
grid 1,1
%pa = param bf16 1024
%pc = param bf16 1024
%ba = buffer bf16 32,32
%bo = buffer bf16 32,32
%acc = acc bf16 32,32
%zero = const bf16 0
copy 32,32 %ba [0] = %pa [0]
store 32,32 %acc = %zero
store 32,32 %bo [0] = %acc
store 32,32 %bo [0] += %acc
copy 32,32 %pc [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the accumulating store parses");
    assert_eq!(
        k.ops()
            .filter(|(_, op)| matches!(op, Op::Store { add: true, .. }))
            .count(),
        1,
        "the `+=` store is the only accumulating one"
    );
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("the accumulating store lowers to the packer's L1 accumulate");
}

/// `+=` from anything but an accumulator is refused by name: only the packer's
/// accumulated store writes a `Dst` value into L1, and a value the program
/// loaded is not that.
#[test]
fn an_accumulating_store_refuses_a_non_accumulator() {
    const PROGRAM: &str = "\
grid 1,1
%pa = param bf16 1024
%pc = param bf16 1024
%ba = buffer bf16 32,32
%bo = buffer bf16 32,32
copy 32,32 %ba [0] = %pa [0]
load 32,32 %x = %ba [0]
store 32,32 %bo [0] = %x
store 32,32 %bo [0] += %x
copy 32,32 %pc [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("it parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole),
        Err(ttStatus::TT_TODO_ACC_STORE),
        "an accumulate from a loaded value has no packer form"
    );
}

#[test]
fn a_bf8_page_is_one_tile_with_its_exponent_block() {
    const PROGRAM: &str = "\
grid 1,1
%p = param bf8 1024
%o = param bf8 1024
%b = buffer bf8 32,32
copy 32,32 %b [0] = %p [0]
copy 32,32 %o [0] = %b [0]
";
    let k = Kernel::parse(PROGRAM).expect("a bf8 tile copy parses");
    // The parameter's page is 1088: 1024 mantissa bytes and 64 shared-exponent
    // bytes, not `1024 * element_bytes`.
    assert_eq!(
        compile::parameter_kinds(&k),
        vec![
            ParamKind::Tensor { page: 1088 },
            ParamKind::Tensor { page: 1088 }
        ]
    );
    compile::compile(&k, crate::mir::Target::Blackhole).expect("the bf8 tile copy lowers");

    // A row of bf8 is not a slice of the page: the exponent block is per tile.
    let row = PROGRAM.replace("copy 32,32 %b [0] = %p [0]", "copy 1,32 %b [0] = %p [0]");
    let err = Kernel::parse(&row).expect_err("a bf8 row copy has no page layout");
    assert_eq!(err, ttStatus::TT_ERROR_COPY_UNIT);

    // The packer writes no bf8 page: a store of one is refused.
    const STORE: &str = "\
grid 1,1
%p = param bf8 1024
%b = buffer bf8 32,32
copy 32,32 %b [0] = %p [0]
load 32,32 %x = %b [0]
store 32,32 %b [0] = %x
";
    let err = Kernel::parse(STORE).expect_err("the packer has no bf8 output");
    assert_eq!(err, ttStatus::TT_ERROR_DATAPATH_DTYPE);
}

/// `bf8` is the canonical spelling and `bfp8` is the deprecated one: both
/// parse to the one `DType::Bf8` variant, one mantissa byte per element and
/// one 1088-byte page per 32x32 tile.
#[test]
fn bf8_is_canonical_and_bfp8_is_the_deprecated_spelling() {
    const PROGRAM: &str = "\
grid 1,1
%p = param bf8 1024
%o = param bf8 1024
%b = buffer bf8 32,32
copy 32,32 %b [0] = %p [0]
copy 32,32 %o [0] = %b [0]
";
    let canonical = Kernel::parse(PROGRAM).expect("param bf8 parses");
    let deprecated =
        Kernel::parse(&PROGRAM.replace("bf8", "bfp8")).expect("param bfp8 is still accepted");
    for k in [&canonical, &deprecated] {
        let of = |name: &str| {
            *k.names
                .iter()
                .find(|(_, n)| n.as_str() == name)
                .map(|(id, _)| id)
                .expect("the program names it")
        };
        assert_eq!(k.dtype(of("p")), DType::Bf8);
        assert_eq!(
            compile::parameter_kinds(k),
            vec![
                ParamKind::Tensor { page: 1088 },
                ParamKind::Tensor { page: 1088 }
            ]
        );
    }
    assert_eq!(DType::Bf8.bytes(), 1);
    assert_eq!(DType::Bf8.tile_bytes(), 1088);
    assert_eq!(DType::Bf8.name(), "bf8");
}

/// `bf4` is the recorded Bf4 contract's IR spelling (`bfp4` accepted as the
/// deprecated one): a 512-byte page of sign-magnitude nibbles with no exponent
/// section, so `tile_bytes` is the page, not `1024 * bytes()`. Before the page
/// size existed a `bf4` parameter would have been staged as 1024 bytes and read
/// as a bf8 page.
#[test]
fn bf4_is_canonical_bfp4_the_deprecated_spelling_and_the_page_is_512_bytes() {
    const PROGRAM: &str = "\
grid 1,1
%p = param bf4 512
%o = param bf4 512
%b = buffer bf4 32,32
copy 32,32 %b [0] = %p [0]
copy 32,32 %o [0] = %b [0]
";
    let canonical = Kernel::parse(PROGRAM).expect("param bf4 parses");
    let deprecated =
        Kernel::parse(&PROGRAM.replace("bf4", "bfp4")).expect("param bfp4 is still accepted");
    for k in [&canonical, &deprecated] {
        let of = |name: &str| {
            *k.names
                .iter()
                .find(|(_, n)| n.as_str() == name)
                .map(|(id, _)| id)
                .expect("the program names it")
        };
        assert_eq!(k.dtype(of("p")), DType::Bf4);
        assert_eq!(k.dtype(of("b")), DType::Bf4);
        assert_eq!(
            compile::parameter_kinds(k),
            vec![
                ParamKind::Tensor { page: 512 },
                ParamKind::Tensor { page: 512 }
            ]
        );
    }
    assert_eq!(DType::Bf4.bytes(), 1);
    assert_eq!(DType::Bf4.tile_bytes(), 512);
    assert_eq!(DType::Bf4.name(), "bf4");
    assert!(DType::Bf4.is_packed() && DType::Bf8.is_packed());
}

#[test]
fn a_bf16_constant_is_the_high_half_of_its_literal() {
    // zyx's `bf16::from_f32`: `(x.to_bits() >> 16) as u16`. The element is the
    // sixteen bits, and the text form is the f32 image they widen to, so the
    // printer and the parser round trip.
    for (literal, bits) in [
        ("0.5", 0x3f00u32),
        ("-1.5", 0xbfc0),
        // Not bf16-exact: the low sixteen bits of the f32 are dropped.
        ("0.3", 0x3e99),
        ("1.1", 0x3f8c),
        ("0.1", 0x3dcc),
    ] {
        let text = format!("%c = const bf16 {literal}\ngrid 1,1\n");
        let k = Kernel::parse(&text).expect("a bf16 constant parses");
        let (_, op) = k.ops().next().expect("the constant");
        assert_eq!(
            *op,
            Op::Const {
                dtype: DType::Bf16,
                bits
            },
            "{literal}"
        );
        // The printed form is the element's f32 image; parsing it truncates back
        // to the same sixteen bits.
        let image = f32::from_bits(bits << 16);
        let decimal = if image.fract() == 0.0 {
            format!("{image:.1}")
        } else {
            format!("{image}")
        };
        let printed = k.to_string();
        assert_eq!(
            printed.lines().next(),
            Some(format!("%c = const bf16 {decimal}").as_str()),
            "the printed form of {literal}: {printed}"
        );
        let again = Kernel::parse(&format!("%c = const bf16 {decimal}\ngrid 1,1\n"))
            .expect("the printed constant parses back");
        assert_eq!(
            *again.ops().next().expect("the constant").1,
            Op::Const {
                dtype: DType::Bf16,
                bits
            }
        );
    }
}

#[test]
fn a_bf16_constant_is_not_its_f32_literal() {
    // `0.1` is neither a bf16 nor an f32 element: the constant keeps the high
    // half, which is a different number.
    let text = "%c = const bf16 0.1\ngrid 1,1\n";
    let k = Kernel::parse(text).expect("it parses");
    let (_, op) = k.ops().next().expect("the constant");
    let Op::Const { bits, .. } = *op else {
        unreachable!("the constant")
    };
    assert_eq!(bits, (0.1f32.to_bits() >> 16) & 0xffff);
    assert_ne!(f32::from_bits(bits << 16), 0.1);
}

#[test]
fn an_implicit_dtype_conversion_is_refused() {
    let text = "\
%a = const f32 1.0
%b = const i32 1
%c = add %a %b
grid 1,1
";
    let err = Kernel::parse(text).expect_err("mixed dtypes");
    assert_eq!(err, ttStatus::TT_ERROR_NO_IMPLICIT_CAST);
}

#[test]
fn maximum_in_place_into_an_accumulator() {
    // The destination is an accumulator, so `maximum` is the no-result
    // in-place form tt-metal's `binary_max_tile` uses.
    let text = "\
%m = acc f32 1,32
%x = acc f32 1,32
%m = maximum %m %x
grid 1,1
";
    let k = Kernel::parse(text).expect("an in-place maximum into an acc");
    assert!(
        k.ops().any(|(_, op)| matches!(op, Op::AccBinary { .. })),
        "maximum with an acc destination is the in-place op"
    );
    // Non-float lanes are refused with the lane dtype's reason.
    let text = "\
%m = acc i32 1,32
%x = acc i32 1,32
%m = maximum %m %x
grid 1,1
";
    let err = Kernel::parse(text).expect_err("an i32 maximum");
    assert_eq!(err, ttStatus::TT_ERROR_ACC_DTYPE);
}

#[test]
fn a_use_before_its_definition_is_refused() {
    let text = "%x = add %a %b\n%a = const i32 1\n%b = const i32 2\ngrid 1,1\n";
    let err = Kernel::parse(text).expect_err("undefined value");
    assert_eq!(err, ttStatus::TT_ERROR_VALUE_UNDEFINED);
}

#[test]
fn a_value_does_not_escape_its_loop() {
    let text = "\
%n = const i32 4
%i = loop %n
%x = add %i %n
endloop
%y = add %x %n
grid 1,1
";
    let err = Kernel::parse(text).expect_err("out of scope");
    assert_eq!(err, ttStatus::TT_ERROR_VALUE_OUT_OF_SCOPE);
}

#[test]
fn a_program_needs_exactly_one_grid() {
    let err = Kernel::parse("%x = const i32 1\n").expect_err("no grid");
    assert_eq!(err, ttStatus::TT_ERROR_GRID);
    let err = Kernel::parse("grid 1,1\ngrid 2,2\n").expect_err("two grids");
    assert_eq!(err, ttStatus::TT_ERROR_GRID);
}

/// A copy kernel over a two-page buffer: the compiler derives the mover
/// programs from the operands, and no compute program exists.
#[test]
fn a_copy_kernel_compiles_to_mover_programs_only() {
    const COPY: &str = "\
%in = param f32 8192
%out = param f32 8192
%b0 = buffer f32 32,64
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %b0 [1] = %in [1]
copy 32,32 %out [0] = %b0 [0]
copy 32,32 %out [1] = %b0 [1]
grid 1,1
";
    let k = Kernel::parse(COPY).expect("the copy kernel parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("the copy kernel compiles");
    assert_eq!(
        m.params,
        vec![
            ParamKind::Tensor { page: 4096 },
            ParamKind::Tensor { page: 4096 }
        ]
    );
    assert!(!m.blackhole().reader.is_empty(), "two inbound copies");
    assert!(!m.blackhole().writer.is_empty(), "two outbound copies");
    assert!(m.blackhole().cores.iter().all(Vec::is_empty), "no compute");
}

/// A tensor parameter names pages and nothing else: the launch hands the
/// module the DRAM bank table, so the compiled parameter is one kind whatever
/// the buffer's allocation is, and its page is one tile of its dtype.
#[test]
fn a_tensor_parameter_is_one_kind_whatever_its_allocation() {
    const PROGRAM: &str = "\
%in = param f32 1024
%w = param f32 4096
%out = param f32 1024
%b0 = buffer f32 32,32
copy 32,32 %b0 [0] = %in [0]
copy 32,32 %out [0] = %b0 [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("a parameter parses");
    let text = k.to_string();
    assert!(
        text.contains("%w = param f32 4096\n"),
        "the declaration is the dtype and the count: {text}"
    );
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("it compiles");
    assert_eq!(
        m.params,
        vec![
            ParamKind::Tensor { page: 4096 },
            ParamKind::Tensor { page: 4096 },
            ParamKind::Tensor { page: 4096 }
        ]
    );
}

/// A `param_mut` the body writes compiles, and its variant is `TensorMut`.
#[test]
fn a_written_param_mut_compiles_as_tensor_mut() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("param_mut parses");
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("a written param_mut compiles");
    assert_eq!(
        m.params,
        vec![
            ParamKind::Tensor { page: 4096 },
            ParamKind::TensorMut { page: 4096 }
        ]
    );
    assert_eq!(m.written, vec![1], "the body writes parameter 1");
}

/// The conv-tap deinterleave shape: a `param_mut` page is written and a row of
/// that same page is read back inside one launch. The writer mover's copy and
/// the reader mover's copy are separate roles with no fence between them, so
/// the card wedged (`TT_ERROR_FIRMWARE_TIMEOUT`, tile (1, 2), 0x4152c,
/// generation 179362); the compiler refuses the body instead.
#[test]
fn a_param_page_written_and_read_back_in_one_launch_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%src = param f32 4096
%tmp = param_mut f32 4096
%bin = buffer f32 32,32
%c32 = const i32 32
%np = const i32 4
%p = loop %np
  copy 32,32 %bin [0] = %src [%p]
  load 32,32 %x = %bin [0]
  store 32,32 %tmp [%p] = %x
  %base = mul %p %c32
  load 1,32 %row = %tmp [%base]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the deinterleave body parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_PARAM_WRITE_READ),
        "a write then a read of one param page in one launch is refused"
    );
}

/// The same write-then-read shape through a **read-only** `param`: a `copy`
/// into it is a mover's DRAM write whatever the declaration says, so a read of
/// that page in the same launch races it exactly like a `param_mut` one. The
/// check used to require `param_mut` and missed this shape; the model's
/// `gdn_chunk::scan_all_tiles` carries its delta state this way.
#[test]
fn a_copy_into_a_read_only_param_written_and_read_back_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%src = param f32 4096
%tmp = param f32 4096
%bin = buffer f32 32,32
%np = const i32 4
%p = loop %np
  copy 32,32 %bin [0] = %src [%p]
  copy 32,32 %tmp [%p] = %bin [0]
  copy 32,32 %bin [0] = %tmp [%p]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the carry body parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_PARAM_WRITE_READ),
        "a copy into a read-only param is a write, and the read races it"
    );
}

/// A page read and then written **with the value it was read as** is legal:
/// the cb circular-buffer operation chain (reader copy → cb → compute → cb → packer store → cb →
/// writer copy) makes the write wait for the read.
#[test]
fn a_page_read_then_written_from_that_read_is_allowed() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
copy 32,32 %bi [0] = %px [0]
load 32,32 %x = %bi [0]
%y = add %x %c1
store 32,32 %bo [0] = %y
copy 32,32 %px [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the update body parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("a dependent in-place update is ordered by the circular-buffer operations");
}

/// The same order with a value that does **not** come from the read: nothing
/// orders the writer mover against the reader mover, so the read may see the
/// write. Refused.
#[test]
fn a_page_read_then_written_from_something_else_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 2048
%pw = param f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %px [0]
load 32,32 %x = %bi [0]
copy 32,32 %bo [0] = %pw [0]
load 32,32 %w = %bo [0]
store 32,32 %px [0] = %w
";
    let k = Kernel::parse(PROGRAM).expect("the body parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_PARAM_WRITE_READ),
        "an unrelated write cannot be ordered after the read"
    );
}

/// Read-then-write inside a loop that repeats with the page standing still is a
/// write-then-read across trips: trip `i`'s write precedes trip `i+1`'s read,
/// whatever the body's order. This is `gdn_chunk::scan_all_tiles`'s carry.
#[test]
fn a_page_read_then_written_inside_a_loop_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,32
%c1 = const f32 1
%c4 = const i32 4
%k = loop %c4
  copy 32,32 %bi [0] = %px [0]
  load 32,32 %x = %bi [0]
  %y = add %x %c1
  store 32,32 %bo [0] = %y
  copy 32,32 %px [0] = %bo [0]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the carry body parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_PARAM_WRITE_READ),
        "a loop carries trip i's write into trip i+1's read"
    );
}

/// The carry buffer the chunk path needs: a prologue loop copies the panel out
/// of the parameter into an L1 buffer, the body carries it there, and a
/// publish loop copies it back. The two loops' page indices are different
/// operands, so the page-by-page match cannot line them up; the buffer's
/// run-time-page bucket supplies the dependency, and the read that supplies it
/// is at or before the read being ordered, which is what proves the publish
/// follows the read (a single reader mover walks its copies in program order).
#[test]
fn a_carry_buffer_published_after_its_fill_is_allowed() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 2048
%bs = buffer f32 32,64
%c2 = const i32 2
%fill = loop %c2
  copy 32,32 %bs [%fill] = %px [%fill]
endloop
%pub = loop %c2
  copy 32,32 %px [%pub] = %bs [%pub]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the carry body parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("a filled carry buffer published after the fill is ordered");
}

/// The same carry over a **two-page** cb, each trip at its own run-time page.
/// The page is not the refusal: `%bs [%k]` names the k-th page under the one
/// address form. What refuses this body is the circular buffer's single
/// consumer (`dataflow_api.h::cb_wait_front`/`cb_pop_front`): the loop's
/// `load` and the publishing `copy` are two reader roles on one `pages_acked`
/// word, so they share the read pointer and one can spend the credit the
/// other's wait counted on. The writer's page must be published to its own cb.
#[test]
fn a_carry_of_more_than_one_page_at_a_run_time_index_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 4096
%bs = buffer f32 32,64
%c1 = const f32 1
%c2 = const i32 2
%fill = loop %c2
  load 32,32 %v0 = %px [%fill]
  store 32,32 %bs [%fill] = %v0
endloop
%k = loop %c2
  load 32,32 %x = %bs [%k]
  %y = add %x %c1
  store 32,32 %bs [%k] = %y
endloop
%pub = loop %c2
  copy 32,32 %px [%pub] = %bs [%pub]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the two-page carry parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_CB_BLOCK),
        "the page is allowed; two consumer roles on one cb is the refusal"
    );
}

/// A cb page filled by the reader mover (`copy`) cannot also be written by the
/// pack (`store`): one page has one producer role. The carry's fill therefore
/// has to be a `load` + `store`, not a `copy`.
#[test]
fn a_cb_page_with_two_producer_roles_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%px = param_mut f32 2048
%bs = buffer f32 32,32
%c1 = const f32 1
%c2 = const i32 2
copy 32,32 %bs [0] = %px [0]
%k = loop %c2
  load 32,32 %x = %bs [0]
  %y = add %x %c1
  store 32,32 %bs [0] = %y
endloop
copy 32,32 %px [0] = %bs [0]
";
    let k = Kernel::parse(PROGRAM).expect("the mixed-producer carry parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_CB_BLOCK),
        "a page the reader fills and the pack rewrites is refused"
    );
}

/// The control: the same body, but the read names a page the launch did not
/// write. It still compiles — the refusal counts pages, it does not reject the
/// parameter.
#[test]
fn a_param_write_and_a_read_of_another_page_compile() {
    const PROGRAM: &str = "\
grid 1,1
%src = param f32 2048
%tmp = param_mut f32 2048
%bin = buffer f32 32,32
%row = buffer f32 1,32
%c0 = const i32 0
%c32 = const i32 32
copy 32,32 %bin [0] = %src [0]
load 32,32 %x = %bin [0]
store 32,32 %tmp [0] = %x
load 1,32 %r = %tmp [%c32]
store 1,32 %row [0] = %r
";
    let k = Kernel::parse(PROGRAM).expect("a different-page body parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("writing page 0 and reading page 1 compiles");
}

/// The loader's F32 norm page grid (`weight_page_program`): it writes every
/// `%po` page and never reads `%po`, so the new refusal does not trip it.
#[test]
fn the_weight_page_grid_does_not_read_its_write() {
    const PROGRAM: &str = "\
grid 1,1
%px = param f32 64
%po = param_mut f32 2048
%bx = buffer f32 1,32
%c32 = const i32 32
%nt = const i32 2
%t = loop %nt
  copy 1,32 %bx [0] = %px [%t]
  %base = mul %t %c32
  %r = loop %c32
    %row = add %base %r
    copy 1,32 %po [%row] = %bx [0]
  endloop
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the weight page grid parses");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("a write-only page grid compiles");
}

/// A `param_mut` the body never writes is refused by name, not silently treated
/// as a read-only parameter.
#[test]
fn an_unwritten_param_mut_is_refused() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("param_mut parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole).err(),
        Some(ttStatus::TT_ERROR_PARAM_MUT_UNWRITTEN),
        "an unwritten param_mut is a declaration error"
    );
}

/// The leniency: a `param` the body writes keeps compiling, and the write still
/// reaches the launch's derived set.
#[test]
fn a_written_param_is_recorded_in_the_write_set() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("param parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("a written param compiles");
    assert_eq!(m.params[1], ParamKind::Tensor { page: 4096 });
    assert_eq!(m.written, vec![1], "the write set does not need param_mut");
}

/// A program that only reads its parameters has an empty write set, so the
/// launch does not record a buffer it never writes.
#[test]
fn a_read_only_program_has_an_empty_write_set() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("it compiles");
    assert_eq!(m.written, vec![1], "out is written");
    let read_only = PROGRAM.replace(
        "copy 32,32 %out [0] = %b [0]\n",
        "load 32,32 %v = %b [0]\n%n = neg %v\nstore 32,32 %b [0] = %n\n",
    );
    let k = Kernel::parse(&read_only).expect("the read-only program parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("it compiles");
    assert!(
        m.written.is_empty(),
        "no parameter is written: {:?}",
        m.written
    );
}

/// A write set names each written parameter once, however many writes the body
/// makes, and never the read-only input.
#[test]
fn the_write_set_names_each_written_parameter_once() {
    const PROGRAM: &str = "\
%in = param f32 2048
%out0 = param f32 2048
%out1 = param f32 1024
%b = buffer f32 32,64
copy 32,32 %b [0] = %in [0]
copy 32,32 %b [1] = %in [1]
copy 32,32 %out0 [0] = %b [0]
copy 32,32 %out0 [1] = %b [1]
copy 32,32 %out1 [0] = %b [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("the program compiles");
    assert_eq!(m.written, vec![1, 2], "out0 and out1, once each");
}

/// `param_mut` round-trips through the text form, so a dump and a reparse keep
/// the declaration.
#[test]
fn param_mut_round_trips_through_the_text_form() {
    const PROGRAM: &str = "\
%in = param f32 1024
%out = param_mut f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let k = Kernel::parse(PROGRAM).expect("param_mut parses");
    let text = k.to_string();
    assert!(
        text.contains("%out = param_mut f32 1024\n"),
        "the declaration keeps its keyword: {text}"
    );
    let again = Kernel::parse(PROGRAM).expect("the source parses a second time");
    assert_eq!(again.to_string(), text, "the text form is stable");
}

/// A scalar cannot be declared `param_mut`: it is a launch argument value, not
/// a DRAM buffer with a write.
#[test]
fn a_scalar_param_mut_is_refused() {
    let err =
        Kernel::parse("%x = param_mut i32 0\n").expect_err("a scalar param_mut is not a program");
    assert_eq!(err, ttStatus::TT_ERROR_PARSE);
}

/// `TensorMut` takes exactly `Tensor`'s argument width and leaves the launch's
/// argument block the same size; the declaration changes nothing at runtime.
#[test]
fn tensor_mut_and_tensor_take_the_same_argument_width() {
    const READ_ONLY: &str = "\
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %in [0]
copy 32,32 %out [0] = %b [0]
grid 1,1
";
    let mutable = READ_ONLY.replace("%out = param f32", "%out = param_mut f32");
    let tensor = compile::compile(
        &Kernel::parse(READ_ONLY).expect("param parses"),
        crate::mir::Target::Blackhole,
    )
    .expect("param compiles");
    let tensor_mut = compile::compile(
        &Kernel::parse(&mutable).expect("param_mut parses"),
        crate::mir::Target::Blackhole,
    )
    .expect("param_mut compiles");
    assert_eq!(
        crate::mover::arg_words(ParamKind::Tensor { page: 4096 }),
        crate::mover::arg_words(ParamKind::TensorMut { page: 4096 })
    );
    assert_eq!(tensor.args_words, tensor_mut.args_words);
}

/// Load, compute, store: the same unified program produces the three compute
/// programs as well as the two mover ones.
#[test]
fn an_elementwise_kernel_compiles_to_all_five_programs() {
    const NEG: &str = "\
%in = param f32 4096
%out = param f32 4096
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
grid 1,1
";
    let k = Kernel::parse(NEG).expect("the elementwise kernel parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("the elementwise kernel compiles");
    assert!(!m.blackhole().reader.is_empty());
    assert!(!m.blackhole().writer.is_empty());
    assert!(
        m.blackhole().cores.iter().all(|c| !c.is_empty()),
        "unpack, math and pack"
    );
}

/// A direct parameter access is the `tt_add_movers` boundary: the caller names
/// `load %in` / `store_to %out`, and the compiler stages it through a buffer and
/// emits the two copies.
#[test]
fn a_direct_parameter_access_gets_its_movers() {
    const DIRECT: &str = "\
%in = param f32 4096
%out = param f32 4096
load 32,32 %x = %in [0]
%y = neg %x
store 32,32 %out [0] = %y
grid 1,1
";
    let k = Kernel::parse(DIRECT).expect("the direct kernel parses");
    k.verify().expect("the direct form verifies");
    let staged = crate::mover::add_movers(&k).expect("the access is staged");
    let buffers = staged
        .ops()
        .filter(|(_, op)| matches!(op, Op::Cb { .. }))
        .count();
    let copies = staged
        .ops()
        .filter(|(_, op)| matches!(op, Op::Copy { .. }))
        .count();
    assert_eq!(buffers, 2, "one staged buffer per direct access");
    assert_eq!(copies, 2, "one inbound and one outbound copy");
    assert!(
        staged
            .ops()
            .filter(|(_, op)| match *op {
                Op::Load { offset, .. } => staged.const_i32(*offset) == Some(0),
                _ => false,
            })
            .count()
            == 1,
        "the staged load reads its buffer at zero"
    );
    // The same program still compiles to all five programs.
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("the direct kernel compiles");
    assert!(!m.blackhole().reader.is_empty(), "the staged inbound copy");
    assert!(!m.blackhole().writer.is_empty(), "the staged outbound copy");
    assert!(
        m.blackhole().cores.iter().all(|c| !c.is_empty()),
        "unpack, math and pack"
    );
}

/// A vector buffer's unit is 32 elements, but a `1,1` access selects one element:
/// that is how a mover reads an index out of a row it copied. A `1,32` access
/// still reads the whole vector.
#[test]
fn a_symbolic_offset_into_a_row_buffer_reads_one_element() {
    const ROW: &str = "\
grid 1,1
%ids = param i32 1024
%ib = buffer i32 1,32
copy 1,32 %ib [0] = %ids [0]
%i = const i32 0
load 1,1 %x = %ib [%i]
load 1,32 %y = %ib [0]
";
    let k = Kernel::parse(ROW).expect("the row program parses");
    k.verify().expect("the row program verifies");
    let value = |name: &str| {
        *k.names
            .iter()
            .find(|(_, n)| n.as_str() == name)
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("`{name}` is defined"))
    };
    assert_eq!(
        k.shape(value("x")),
        RegShape::Scalar,
        "a `1,1` access is one element"
    );
    assert_eq!(
        k.shape(value("y")),
        RegShape::Row,
        "a `1,32` access is the whole row"
    );
}

/// One offset, one meaning: it counts units of the access shape, so the same
/// index names a page for a `32,32` tile, a row for a `1,32`, a column for a
/// `32,1` and an element for a `1,1`. Nothing else tells a narrow access which part
/// of the page it means.
#[test]
fn the_offset_counts_units_of_the_access_shape() {
    const PROGRAM: &str = "\
grid 1,1
%p = param f32 2048
%b = buffer f32 32,64
copy 32,32 %b [0] = %p [0]
copy 32,32 %b [1] = %p [1]
load 32,32 %t = %b [1]
load 1,32 %r = %b [5]
load 32,1 %c = %b [3]
load 1,1 %d = %b [7]
";
    let k = Kernel::parse(PROGRAM).expect("the units parse");
    let units: Vec<([u32; 2], Option<i32>)> = k
        .ops()
        .filter_map(|(_, op)| match *op {
            Op::Load { offset, shape, .. } => Some((shape, k.const_i32(offset))),
            _ => None,
        })
        .collect();
    assert_eq!(
        units,
        vec![
            ([32, 32], Some(1)),
            ([1, 32], Some(5)),
            ([32, 1], Some(3)),
            ([1, 1], Some(7)),
        ],
        "each access counts its own unit"
    );
    // The text form prints the one index back unchanged: the shape carries the
    // unit, so there is no second number to print.
    let printed = k.to_string();
    for line in [
        "load 32,32 %t = %b [1]",
        "load 1,32 %r = %b [5]",
        "load 1,1 %d = %b [7]",
    ] {
        assert!(printed.contains(line), "{line} in\n{printed}");
    }
}

/// A narrow access against a parameter counts units of its shape, and the mover
/// stages each unit as its own page: the cb's page is the unit (`1,32`), the
/// copy moves that unit at the unit's own index, and the access against the cb
/// names page zero, because the value is the page.
#[test]
fn a_narrow_parameter_access_is_staged_as_its_own_page() {
    const PROGRAM: &str = "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%i = const i32 37
load 1,32 %x = %p [%i]
store 1,32 %o [%i] = %x
";
    let k = Kernel::parse(PROGRAM).expect("a narrow parameter access parses");
    let staged = crate::mover::add_movers(&k).expect("the access is staged");
    let pages: Vec<[crate::ir::Dim; 2]> = staged
        .ops()
        .filter_map(|(_, op)| match *op {
            Op::Cb { page, .. } => Some(page),
            _ => None,
        })
        .collect();
    assert!(
        pages.contains(&[1, 32]),
        "a 1,32 access stages a 1,32 page: {pages:?}"
    );
    // The index is the unit's own: no page/row division anywhere.
    for (at, op) in staged.ops() {
        if let Op::Binary { op, b, .. } = *op {
            if matches!(op, crate::ir::BOp::Div | crate::ir::BOp::Mod)
                && staged.const_i32(b) == Some(32)
            {
                panic!("a narrow access splits its index at {at:?}");
            }
        }
    }
    // The access against the cb names page zero.
    let mut named = 0;
    for (_, op) in staged.ops() {
        match *op {
            Op::Load { offset, .. } | Op::Store { offset, .. } => {
                named += usize::from(staged.const_i32(offset) == Some(0));
            }
            _ => {}
        }
    }
    assert!(named >= 2, "the cb's own page is named by each access");
    // The staged program is what verification sees, and it holds.
    staged.verify().expect("the staged program verifies");
}

/// The access shape is the unit: a copy's unit has to be one NoC request, a
/// shape between the four is refused, and the lanes of a vector index fill one
/// `L1` page exactly.
#[test]
fn an_access_shape_is_the_unit_a_copy_moves() {
    use ttStatus as S;
    let refused = |text: &str| Kernel::parse(text).expect_err("the program is refused");

    assert_eq!(
        refused(
            "\
grid 1,1
%p = param f32 1024
%b = buffer f32 1,1
copy 1,1 %b [0] = %p [0]
"
        ),
        S::TT_ERROR_COPY_UNIT,
        "one element is not a NoC request"
    );
    assert_eq!(
        refused(
            "\
grid 1,1
%p = param f32 1024
%b = buffer f32 32,32
copy 16,16 %b [0] = %p [0]
"
        ),
        S::TT_ERROR_ACCESS_SHAPE,
        "`16,16` is not one of the four units"
    );
    // One base per element of a vector index, one request per lane: the lanes
    // fill the page exactly, so 32 rows of a tile-sized buffer gather in 32
    // requests.
    const GATHER: &str = "\
grid 1,1
%ids = param i32 32
%w = param f32 32768
%out = param f32 1024
%ib = buffer i32 1,32
%wb = buffer f32 32,32
copy 1,32 %ib [0] = %ids [0]
load 1,32 %rows = %ib [0]
copy 1,32 %wb [0] = %w [%rows]
copy 32,32 %out [0] = %wb [0]
";
    // The gather is one request per lane, and the mover reads the lane bases out
    // of the page it copied: a compile-time L1 address, which `plan_cbs` places
    // before the lowering so the mover can name it.
    let k = Kernel::parse(GATHER).expect("the vector index is 32 lanes");
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("the gather is data movement");
    assert!(
        !m.blackhole().reader.is_empty(),
        "the gather is data movement"
    );

    // A tile per lane would need 32 pages, not one.
    assert_eq!(
        refused(
            "\
grid 1,1
%pid = param i32 32
%w = param f32 32768
%b = buffer f32 32,32
%idxb = buffer i32 1,32
copy 1,32 %idxb [0] = %pid [0]
load 1,32 %i = %idxb [0]
copy 32,32 %b [0] = %w [%i]
"
        ),
        S::TT_ERROR_COPY_LANES,
        "32 tiles are not the page's 32 rows"
    );
    // The L1 side is the cb's page, so it names one base, not a vector.
    assert_eq!(
        refused(
            "\
grid 1,1
%pid = param i32 32
%w = param f32 32768
%b = buffer f32 32,32
%idxb = buffer i32 1,32
copy 1,32 %idxb [0] = %pid [0]
load 1,32 %i = %idxb [0]
copy 1,32 %b [%i] = %w [%i]
"
        ),
        S::TT_TODO_MULTI_LANE,
        "a vector names 32 destination pages"
    );
}

/// A row run is `m` rows of a tile page moved as two face runs. The run's start
/// row is the parameter index's low five bits, and it must stay inside one
/// 16-row face band: a run that ends in the next band is not one run per face,
/// so it is refused at lowering rather than emitted as a wrong request.
#[test]
fn a_row_run_stays_inside_one_face_band() {
    use ttStatus as S;
    let compile = |text: &str| {
        Kernel::parse(text).and_then(|k| compile::compile(&k, crate::mir::Target::Blackhole))
    };
    for (shape, base) in [
        ("4,32", 0),
        ("4,32", 4),
        ("4,32", 12),
        ("8,32", 0),
        ("8,32", 8),
        ("16,32", 0),
        ("16,32", 16),
    ] {
        let text = format!(
            "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%b = buffer f32 32,32
copy {shape} %b [0] = %p [{base}]
copy 32,32 %o [0] = %b [0]
"
        );
        compile(&text)
            .unwrap_or_else(|e| panic!("a {shape} run at row {base} is two face runs: {e:?}"));
    }
    let refused = |shape: &str, base: i32| {
        let text = format!(
            "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%b = buffer f32 32,32
copy {shape} %b [0] = %p [{base}]
copy 32,32 %o [0] = %b [0]
"
        );
        match Kernel::parse(&text) {
            Ok(k) => compile::compile(&k, crate::mir::Target::Blackhole)
                .expect_err("the run crosses a face band"),
            Err(e) => e,
        }
    };
    // 14..17 and 12..19 cross rows 16; 8..23 starts at row 8 and crosses.
    for (shape, base) in [("4,32", 14), ("8,32", 12), ("16,32", 8), ("16,32", 20)] {
        assert_eq!(
            refused(shape, base),
            S::TT_ERROR_ACCESS_SHAPE,
            "a {shape} run at row {base} crosses a 16-row face band"
        );
    }
    // The start row has to fold: a loop index names no row this pass can check.
    let dynamic = "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%b = buffer f32 32,32
%n = const i32 4
%k = loop %n
copy 4,32 %b [0] = %p [%k]
copy 32,32 %o [0] = %b [0]
endloop
";
    assert_eq!(
        compile(dynamic).expect_err("a run start that does not fold is refused"),
        S::TT_ERROR_ACCESS_SHAPE,
        "a run's start row must fold"
    );
    // A run crosses a page too, and the page rule still refuses it.
    assert_eq!(
        refused("16,32", 24),
        S::TT_ERROR_ACCESS_SHAPE,
        "24..39 crosses the page that ends at row 32"
    );
    // The run is one `copy`, so it stays one write into one page: the circular-buffer operation
    // is one reserve and one push, exactly as a tile copy has.
    let text = "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%b = buffer f32 32,32
copy 4,32 %b [0] = %p [0]
copy 32,32 %o [0] = %b [0]
";
    let k = Kernel::parse(text).expect("the run parses");
    let k = crate::unroll::unroll(&k).expect("no loops");
    let k = crate::unfold::unfold(&k).expect("no unfolded op");
    let k = crate::fuse_matmul_transpose::fuse_matmul_transpose(&k).expect("no transpose");
    let mut k = crate::mover::add_movers(&k).expect("the run stages");
    k.sync_cbs().expect("the run's circular-buffer operation");
    let (mut reserves, mut pushes) = (0, 0);
    for (_, op) in k.ops() {
        match *op {
            Op::Reserve { .. } => reserves += 1,
            Op::Push { .. } => pushes += 1,
            _ => {}
        }
    }
    assert_eq!(
        (reserves, pushes),
        (1, 1),
        "a row run is one write into one page"
    );
}

/// A narrow `load`/`store` names the page that holds its unit: a `1,32` page is
/// the value, so the run is sixteen elements to a `Dst` row. A tile-holding page
/// read as a narrow value is loud `TT_TODO_ACCESS_SHAPE` when the value lands in
/// `Dst` — the run would name another tile row's elements — but an `Src` reader
/// takes it as it is, because the FPU's broadcast reads row 0 of each face and
/// that is what a tile page holds. A column is refused everywhere it would need
/// a lane layout. The one narrow load that runs without a datapath is the
/// mover's lane bases (`load 1,32` whose only reader is a copy's index), which
/// `an_access_shape_is_the_unit_a_copy_moves` gates.
#[test]
fn a_narrow_access_names_a_page_of_its_own_unit() {
    use ttStatus as S;
    let case = |what: &str, text: &str, want: S| {
        let err = match Kernel::parse(text) {
            Ok(k) => compile::compile(&k, crate::mir::Target::Blackhole).expect_err(what),
            Err(e) => e,
        };
        assert_eq!(err, want, "{what}");
    };
    // A tile-holding page cannot be read into `Dst` as a row or a column: the
    // value is not the page, so the run would name another tile row's elements.
    for shape in ["1,32", "32,1"] {
        let text = format!(
            "\
grid 1,1
%p = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %p [0]
load {shape} %x = %b [0]
%y = neg %x
"
        );
        case(&format!("a {shape} load"), &text, S::TT_TODO_ACCESS_SHAPE);
    }
    // The FPU's broadcast is the exception: it reads the row out of the tile's
    // face, so a row taken from a tile page feeds it without an unpack.
    Kernel::parse(
        "\
grid 1,1
%p = param tf32 1024
%o = param f32 1024
%b = buffer tf32 32,32
%c = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %b [0] = %p [0]
copy 32,32 %c [0] = %p [0]
load 32,32 %t = %b [0]
load 1,32 %r = %c [0]
%y = mul %t %r
%yf = cast %y to f32
store 32,32 %bo [0] = %yf
copy 32,32 %o [0] = %bo [0]
",
    )
    .and_then(|k| compile::compile(&k, crate::mir::Target::Blackhole))
    .expect("a row of a tile page feeds the FPU's broadcast");
    // A row page holds the value: the load runs, the body walks row pair zero,
    // and the pack writes the two rows back.
    Kernel::parse(
        "\
grid 1,1
%p = param f32 1024
%o = param f32 1024
%v = buffer f32 1,32
%vo = buffer f32 1,32
copy 1,32 %v [0] = %p [0]
load 1,32 %x = %v [0]
%y = neg %x
store 1,32 %vo [0] = %y
copy 1,32 %o [0] = %vo [0]
",
    )
    .and_then(|k| compile::compile(&k, crate::mir::Target::Blackhole))
    .expect("a 1,32 row through a 1,32 page compiles");
    // The page follows the consumer (`mover::page_of`), and neither layout
    // serves the other reader. A declared row page cannot feed the broadcast:
    // its second sixteen elements sit at the next face row of one face, while the
    // broadcast reads them at the next face -- past a 128-byte page.
    case(
        "a declared row page feeding the broadcast",
        "\
grid 1,1
%p = param tf32 1024
%o = param f32 1024
%t = buffer tf32 32,32
%v = buffer tf32 1,32
%bo = buffer f32 32,32
copy 32,32 %t [0] = %p [0]
copy 1,32 %v [0] = %p [0]
load 32,32 %a = %t [0]
load 1,32 %r = %v [0]
%y = mul %a %r
%yf = cast %y to f32
store 32,32 %bo [0] = %yf
copy 32,32 %o [0] = %bo [0]
",
        S::TT_TODO_ACCESS_SHAPE,
    );
    // And one value read by both a broadcast and a lane body has no page: the
    // `Src` reader needs the tile layout and the `Dst` body the contiguous one.
    case(
        "a row read by a broadcast and by a lane body",
        "\
grid 1,1
%p = param tf32 1024
%o = param f32 1024
%t = buffer tf32 32,32
%v = buffer tf32 1,32
%bo = buffer f32 32,32
copy 32,32 %t [0] = %p [0]
copy 1,32 %v [0] = %p [0]
load 32,32 %a = %t [0]
load 1,32 %r = %v [0]
%y = mul %a %r
%yf = cast %y to f32
%rf = cast %r to f32
%z = neg %rf
store 32,32 %bo [0] = %yf
copy 32,32 %o [0] = %bo [0]
",
        S::TT_TODO_ACCESS_SHAPE,
    );
    // A row of a bf16 parameter is refused: its half is 32 bytes, and a NoC read
    // needs its two addresses congruent mod 64, which no fixed L1 placement of
    // an odd row can satisfy (`lower::narrow_pair`).
    case(
        "a bf16 row of a parameter",
        "\
grid 1,1
%p = param bf16 1024
%v = buffer bf16 1,32
copy 1,32 %v [0] = %p [0]
",
        S::TT_TODO_ACCESS_SHAPE,
    );

    // A column page is a page of its own too, but a column has no lane layout
    // yet: a column copy is not even a unit the verifier admits, so such a page
    // cannot be filled from a parameter at all.
    case(
        "a 32,1 copy from a parameter",
        "\
grid 1,1
%p = param f32 1024
%v = buffer f32 32,1
copy 32,1 %v [0] = %p [0]
load 32,1 %x = %v [0]
%y = neg %x
",
        S::TT_ERROR_COPY_UNIT,
    );
    // A store of an accumulator is the one narrow store the verifier admits
    // (the region is packed whole and the mask trims it); the pack of a narrow
    // access is the whole masked page, so it has no lowering either.
    for shape in ["1,32", "32,1", "1,1"] {
        let text = format!(
            "\
grid 1,1
%out = param f32 1024
%bo = buffer f32 32,32
%acc = acc f32 {shape}
%zero = const f32 0
store 32,32 %acc = %zero
store {shape} %bo [0] = %acc
copy 32,32 %out [0] = %bo [0]
"
        );
        case(
            &format!("a {shape} acc store"),
            &text,
            S::TT_TODO_ACCESS_SHAPE,
        );
    }
}

/// A constant-bound loop stays a loop: the movers and the compute roles get a
/// RISC-V branch, not a copy of the body per iteration.
#[test]
fn a_constant_loop_becomes_a_branch() {
    const LOOP_TWO: &str = "\
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%two = const i32 2
%step = const i32 1
%i = loop %two
%o = mul %i %step
copy 32,32 %bi [0] = %in [%o]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [%o] = %bo [0]
endloop
grid 1,1
";
    let k = Kernel::parse(LOOP_TWO).expect("the loop kernel parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("the loop kernel compiles");
    assert!(!m.blackhole().reader.is_empty() && !m.blackhole().writer.is_empty());
    assert!(m.blackhole().cores.iter().all(|c| !c.is_empty()));
    // Both movers branch backwards: one body, run twice.
    assert!(has_backward_jump(&m.blackhole().reader), "the reader loops");
    assert!(has_backward_jump(&m.blackhole().writer), "the writer loops");
    for (role, words) in ["t0", "t1", "t2"].into_iter().zip(&m.blackhole().cores) {
        assert!(has_backward_jump(words), "{role} loops");
    }
}

/// A RISC-V `JAL` (opcode `0x6f`) whose J-type immediate is negative: the
/// back edge of a loop body. The edge is a `bgeu` over a long `jal` because a
/// body can be larger than the +-4 KiB a B-type branch reaches.
fn has_backward_jump(words: &[u32]) -> bool {
    words.iter().any(|word| {
        word & 0x7f == 0x6f && {
            // imm[20] is the sign bit, in the word's bit 31.
            let imm20 = (word >> 31) & 1;
            imm20 == 1
        }
    })
}

/// A loop whose bound is a launch-bound scalar becomes the same RISC-V branch:
/// the count is loaded from the arguments in each role, and the movers branch.
#[test]
fn a_dynamic_loop_becomes_a_branch() {
    const DYNAMIC: &str = "\
%n = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,32
%i = loop %n
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
grid 1,1
";
    let k = Kernel::parse(DYNAMIC).expect("the dynamic loop parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole).expect("a dynamic loop is lowered");
    assert!(has_backward_jump(&m.blackhole().reader), "the reader loops");
    assert!(has_backward_jump(&m.blackhole().writer), "the writer loops");
    for (role, words) in ["t0", "t1", "t2"].into_iter().zip(&m.blackhole().cores) {
        assert!(has_backward_jump(words), "{role} loops");
    }
}

/// A scalar launch argument the datapath reads is not index arithmetic: the
/// reader loads the argument word into a page it publishes, and the unpacker
/// stages that page in `Dst` for the lane op's `SFPLOAD`.
#[test]
fn a_runtime_scalar_reaches_the_datapath() {
    const SCALED: &str = "\
%pos = param i32 0
%in = param i32 1024
%out = param i32 1024
%bi = buffer i32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = mul %x %pos
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
grid 1,1
";
    let k = Kernel::parse(SCALED).expect("the scalar operand parses");
    k.verify().expect("the scalar operand verifies");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("a scalar launch argument is lowered");
    assert!(
        !m.blackhole().reader.is_empty(),
        "the reader stages the scalar page"
    );
    assert!(
        m.blackhole().cores.iter().all(|core| !core.is_empty()),
        "the compute programs stage and read the scalar"
    );
}

/// `grid.x`/`grid.y` name this core's logical coordinate, and a grid extent may
/// be a launch-bound scalar.
#[test]
fn the_grid_is_symbolic_and_the_coordinate_is_a_value() {
    const SYMBOLIC: &str = "\
%nx = param i32 0
%ny = param i32 0
%in = param f32 2048
%out = param f32 2048
%x = grid.x
%y = grid.y
%o = mul %x %ny
%o2 = add %o %y
%bi = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bi [0] = %in [%o2]
load 32,32 %v = %bi [0]
%n = neg %v
store 32,32 %bo [0] = %n
copy 32,32 %out [%o2] = %bo [0]
grid %nx,%ny
";
    let k = Kernel::parse(SYMBOLIC).expect("the symbolic grid parses");
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("the symbolic grid compiles");
    assert_eq!(
        m.params,
        vec![
            ParamKind::Scalar,
            ParamKind::Scalar,
            ParamKind::Tensor { page: 4096 },
            ParamKind::Tensor { page: 4096 }
        ]
    );
}

/// Comparisons produce a `bool`, `sel` takes one, and `relu` is not an op:
/// the set is zyx's `BOp`/`UOp` plus `sel` and `matmul`.
#[test]
fn comparisons_make_a_bool_and_sel_takes_one() {
    const SELECT: &str = "\
%x = const i32 3
%y = const i32 5
%lt = cmplt %x %y
%m = sel %lt %x %y
grid 1,1
";
    let k = Kernel::parse(SELECT).expect("the select program parses");
    k.verify().expect("it verifies");
    let of = |name: &str| {
        *k.names
            .iter()
            .find(|(_, n)| n.as_str() == name)
            .map(|(id, _)| id)
            .expect("the program names it")
    };
    assert_eq!(k.dtype(of("lt")), DType::Bool, "cmplt is bool");
    assert_eq!(k.dtype(of("m")), DType::I32, "sel is i32");

    // A bool condition is required, and a value with no bool is not one.
    let bad = "%x = const i32 3\n%m = sel %x %x %x\ngrid 1,1\n";
    let err = Kernel::parse(bad).expect_err("an i32 condition is refused");
    assert_eq!(err, ttStatus::TT_ERROR_CONDITION_NOT_BOOL);

    let err =
        Kernel::parse("%x = const i32 3\n%y = relu %x\ngrid 1,1\n").expect_err("relu is not an op");
    assert_eq!(err, ttStatus::TT_ERROR_PARSE);
}

/// A bitcast is a reinterpretation, not a conversion: the bits are the value, so
/// the two dtypes must be the same width. It lowers to nothing at all.
#[test]
fn a_bitcast_is_the_same_bits_under_another_name() {
    const SAME: &str = "\
%in = param f32 2048
%out = param i32 2048
%bi = buffer f32 32,32
%bo = buffer i32 32,32
copy 32,32 %bi [0] = %in [0]
load 32,32 %x = %bi [0]
%y = bitcast %x to i32
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
grid 1,1
";
    let k = Kernel::parse(SAME).expect("a bitcast between 32-bit dtypes");
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("a bitcast lowers to nothing");
    // The unpacker copies the page into `Dst` and the packer reads it back out;
    // a bitcast issues no instruction of its own, so no math program exists —
    // and the runtime does not start a role it has no words for.
    assert!(
        !m.blackhole().cores[0].is_empty() && !m.blackhole().cores[2].is_empty(),
        "unpack and pack"
    );
    assert!(
        m.blackhole().cores[1].is_empty(),
        "a bitcast is a copy, not a math program"
    );

    // 32 bits do not fit a 16-bit dtype, and a bitcast may not convert.
    const NARROW: &str = "\
%b = buffer f32 32,32
load 32,32 %x = %b [0]
%y = bitcast %x to bf16
grid 1,1
";
    let err = Kernel::parse(NARROW).expect_err("a narrower dtype cannot hold the bits");
    assert_eq!(err, ttStatus::TT_ERROR_BITCAST_WIDTH);
}

/// `a x b` accumulating into an `acc` over two `tf32` tiles: the operands must
/// be `load`s, because the Matrix Unit's `SrcA`/`SrcB` are filled by the
/// unpacker from a CB page.
const MATMUL: &str = "\
grid 1,1
%pa = param tf32 1024
%pb = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pb [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";

#[test]
fn a_matmul_compiles_to_the_matrix_unit() {
    let k = Kernel::parse(MATMUL).expect("it parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    assert_eq!(m.params.len(), 3);
}

#[test]
fn a_matmul_is_refused_for_what_the_matrix_unit_cannot_take() {
    use ttStatus as S;
    let case = |what: &str, text: &str, want: S| {
        let err = match Kernel::parse(text) {
            Ok(k) => compile::compile(&k, crate::mir::Target::Blackhole).expect_err(what),
            Err(e) => e,
        };
        assert_eq!(err, want, "{what}");
    };

    // An operand the datapath computed has no page of its own; the compiler
    // stages it: it owns a page and packs the value into it, so the Matrix Unit
    // still reads `Src` from L1. Three caller buffers plus that page.
    const NEGATED: &str = "\
grid 1,1
%pa = param tf32 1024
%out = param f32 1024
%ba = buffer tf32 32,32
%bb = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pa [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
%af = cast %a to f32
%n = neg %af
%nt = cast %n to tf32
matmul %m %nt %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";
    let k = Kernel::parse(NEGATED).expect("a negated operand parses");
    let m =
        compile::compile(&k, crate::mir::Target::Blackhole).expect("a negated operand is staged");
    assert_eq!(m.cbs.len(), 4, "three buffers and the staging page");

    // The destination is not an accumulator. Only an `acc` is written in place
    // by the Matrix Unit; a buffer is L1 and a value is immutable.
    case(
        "a buffer where the accumulator goes",
        "\
grid 1,1
%pa = param f32 1024
%out = param f32 1024
%ba = buffer f32 32,32
%bb = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pa [0]
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %bo %a %b
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_ACC,
    );

    // An accumulator whose shape is a reduce's (a vector, not a tile): the
    // Matrix Unit writes a whole 32x32 tile and has no fold to accumulate into.
    case(
        "a 1,32 accumulator",
        "\
grid 1,1
%pa = param f32 1024
%out = param f32 1024
%ba = buffer f32 32,32
%bb = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pa [0]
%m = acc f32 1,32
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_ACC,
    );

    // A bf16 accumulator in a module whose `Dst` is 32-bit: the Matrix Unit
    // would accumulate in FP32, not at the bf16 the accumulator names.
    case(
        "bf16 accumulation beside an f32 value",
        "\
grid 1,1
%pa = param bf16 1024
%pf = param f32 1024
%out = param bf16 1024
%of = param f32 1024
%ba = buffer bf16 32,32
%bb = buffer bf16 32,32
%bf = buffer f32 32,32
%bg = buffer f32 32,32
%bo = buffer bf16 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pa [0]
copy 32,32 %bf [0] = %pf [0]
%m = acc bf16 32,32
%zero = const bf16 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
load 32,32 %f = %bf [0]
%g = neg %f
store 32,32 %bg [0] = %g
copy 32,32 %of [0] = %bg [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_ACCUM_WIDE,
    );

    // `f32` operands are TF32 in `Src` and cannot accumulate into a 16-bit
    // `Dst`.
    case(
        "f32 operands, bf16 accumulator",
        "\
grid 1,1
%pa = param f32 1024
%out = param bf16 1024
%ba = buffer f32 32,32
%bb = buffer f32 32,32
%bo = buffer bf16 32,32
copy 32,32 %ba [0] = %pa [0]
copy 32,32 %bb [0] = %pa [0]
%m = acc bf16 32,32
%zero = const bf16 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
load 32,32 %b = %bb [0]
matmul %m %a %b
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_DTYPE,
    );

    // An `i32` operand: integer matmul is `Int8`/`Int32` `Src` formats and a
    // different set of phases.
    case(
        "i32 operands",
        "\
grid 1,1
%pa = param i32 1024
%out = param i32 1024
%ba = buffer i32 32,32
%bo = buffer i32 32,32
copy 32,32 %ba [0] = %pa [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %ba [0]
matmul %m %a %a
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_DTYPE,
    );
}

#[test]
fn an_acc_is_one_32x32_tile_of_an_accumulating_dtype() {
    use ttStatus as S;
    let case = |what: &str, text: &str, want: S| {
        let err = Kernel::parse(text).expect_err(what);
        assert_eq!(err, want, "{what}");
    };
    case(
        "a 16x16 accumulator",
        "%m = acc f32 16,16\ngrid 1,1\n",
        S::TT_ERROR_ACC_SHAPE,
    );
    case(
        "an i32 accumulator",
        "%m = acc i32 32,32\ngrid 1,1\n",
        S::TT_ERROR_ACC_DTYPE,
    );
    // The four shapes an `acc` may have. `32,32` is `matmul`'s; the others are
    // a reduce's, and the shape picks the fold.
    for shape in ["1,32", "32,1", "1,1", "32,32"] {
        let text = format!("%m = acc f32 {shape}\ngrid 1,1\n");
        let k = Kernel::parse(&text).unwrap_or_else(|e| panic!("acc f32 {shape}: {e}"));
        assert_eq!(k.len(), 4, "acc f32 {shape}");
    }
    // `tf32` is a `Src` operand and has no `Dst` mode: an accumulator cannot
    // hold one.
    case(
        "a tf32 accumulator",
        "%m = acc tf32 32,32\ngrid 1,1\n",
        S::TT_ERROR_ACC_DTYPE,
    );
    // A `tf32` parameter is accepted: its page holds `f32` bits.
    Kernel::parse("%p = param tf32 1024\n%b = buffer tf32 32,32\ngrid 1,1\n")
        .expect("a tf32 parameter and buffer");
    // A store into an accumulator names no offset, and only a constant fills
    // it.
    case(
        "an offset on an accumulator store",
        "\
grid 1,1
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m [1024] = %zero
",
        S::TT_ERROR_ACC_OFFSET,
    );
    case(
        "a tile stored into an accumulator",
        "\
grid 1,1
%p = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %p [0]
%m = acc f32 32,32
load 32,32 %x = %b [0]
store 32,32 %m = %x
",
        S::TT_TODO_ACC_STORE,
    );
}

/// The `Src` operand rule: `matmul`, `sum`, `max` and the FPU broadcast take
/// `tf32` or `bf16`; a lane op takes `f32`/`bf16`/`i32`/`bool`; a `tf32` value
/// is refused everywhere else, and the only op that changes a dtype is `cast`.
#[test]
fn a_src_operand_is_tf32_or_bf16_and_a_lane_operand_is_not_tf32() {
    use ttStatus as S;
    let refused = |what: &str, text: &str, want: S| {
        let err = Kernel::parse(text).expect_err(what);
        assert_eq!(err, want, "{what}");
    };
    // A `tf32` matmul operand is the intended spelling.
    Kernel::parse(
        "\
grid 1,1
%pa = param tf32 1024
%bo = buffer tf32 32,32
%bf = buffer f32 32,32
%out = param f32 1024
copy 32,32 %bo [0] = %pa [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %bo [0]
matmul %m %a %a
store 32,32 %bf [0] = %m
copy 32,32 %out [0] = %bf [0]
",
    )
    .expect("a tf32 matmul operand");
    // An `f32` operand has no `Src` form: it must be cast to `tf32` first.
    refused(
        "an f32 matmul operand",
        "\
grid 1,1
%pa = param f32 1024
%bo = buffer f32 32,32
%out = param f32 1024
copy 32,32 %bo [0] = %pa [0]
%m = acc f32 32,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %a = %bo [0]
matmul %m %a %a
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_MATMUL_DTYPE,
    );
    // A lane op has no `tf32` mode in `Dst`.
    refused(
        "a tf32 lane operand",
        "\
grid 1,1
%pa = param tf32 1024
%bo = buffer tf32 32,32
copy 32,32 %bo [0] = %pa [0]
load 32,32 %a = %bo [0]
%n = neg %a
",
        S::TT_ERROR_DATAPATH_DTYPE,
    );
    // The FPU broadcast is a `Src` reader, so an `f32` pair is refused and a
    // `tf32` pair parses.
    let broadcast = |dtype: &str| {
        format!(
            "\
grid 1,1
%pa = param {dtype} 1024
%pr = param {dtype} 1024
%bx = buffer {dtype} 32,32
%br = buffer {dtype} 32,32
copy 32,32 %bx [0] = %pa [0]
copy 32,32 %br [0] = %pr [0]
load 32,32 %x = %bx [0]
load 1,32 %r = %br [0]
%y = mul %x %r
"
        )
    };
    refused(
        "an f32 broadcast",
        &broadcast("f32"),
        S::TT_ERROR_DATAPATH_DTYPE,
    );
    Kernel::parse(&broadcast("tf32")).expect("a tf32 broadcast");
    // A copy takes matching page dtypes; a `tf32` buffer is not an `f32` one.
    refused(
        "a copy across the tf32 page",
        "\
grid 1,1
%p = param f32 1024
%b = buffer tf32 32,32
copy 32,32 %b [0] = %p [0]
",
        S::TT_ERROR_COPY_CAST,
    );
    // The two type-level casts are the way in and out of `Src`.
    Kernel::parse(
        "\
grid 1,1
%p = param f32 1024
%b = buffer f32 32,32
copy 32,32 %b [0] = %p [0]
load 32,32 %x = %b [0]
%t = cast %x to tf32
%f = cast %t to f32
",
    )
    .expect("the tf32 casts");
}

/// One tile in and one tile out, with `body` as the reduce: the program a
/// reduce gate is written as. `acc` is the accumulator's shape, which is also
/// the fold; `with_scaler` adds the second operand, which `max` does not name.
fn reduce_program(acc: &str, body: &str, with_scaler: bool) -> String {
    let mut s = String::from("grid 1,1\n%px = param tf32 1024\n");
    if with_scaler {
        s.push_str("%ps = param tf32 1024\n");
    }
    s.push_str("%out = param f32 1024\n%bx = buffer tf32 32,32\n");
    if with_scaler {
        s.push_str("%bs = buffer tf32 32,32\n");
    }
    s.push_str("%bo = buffer f32 32,32\ncopy 32,32 %bx [0] = %px [0]\n");
    if with_scaler {
        s.push_str("copy 32,32 %bs [0] = %ps [0]\n");
    }
    s.push_str(&format!(
        "%m = acc f32 {acc}\n%zero = const f32 0\nstore 32,32 %m = %zero\nload 32,32 %x = %bx [0]\n"
    ));
    if with_scaler {
        s.push_str("load 32,32 %s = %bs [0]\n");
    }
    s.push_str(body);
    s.push_str("\nstore 32,32 %bo [0] = %m\ncopy 32,32 %out [0] = %bo [0]\n");
    s
}

/// The three accumulator shapes and both folds parse; the shape is the axis.
/// `sum` names the scaler; `max` does not, because `GMPOOL` applies only the
/// exponent of a non-unity scaler.
#[test]
fn the_reduce_forms_parse() {
    for (acc, body, with_scaler) in [
        ("32,1", "sum %m %x %s", true),
        ("1,32", "sum %m %x %s", true),
        ("1,1", "sum %m %x %s", true),
        ("32,1", "max %m %x", false),
        ("1,32", "max %m %x", false),
        ("1,1", "max %m %x", false),
    ] {
        let text = reduce_program(acc, body, with_scaler);
        let k = Kernel::parse(&text).unwrap_or_else(|e| panic!("{acc} {body} parses: {e}"));
        assert!(!k.ops.is_empty(), "{acc} {body}");
    }
    // The direction word is the shape's job now, so it no longer parses.
    for body in ["sum row %m %x %s", "max col %m %x"] {
        let text = reduce_program("1,32", body, body.starts_with("sum"));
        assert!(
            Kernel::parse(&text).is_err(),
            "`{body}` still spells a direction"
        );
    }
}

/// The accumulator's declared dtype is the fold's: a bf16 tile folded into an
/// f32 `Dst` is a legal program (the fold accumulates at the acc's width).
#[test]
fn a_wider_acc_parses_and_compiles() {
    const PROGRAM: &str = "\
grid 1,1
%px = param bf16 1024
%ps = param bf16 1024
%out = param f32 1024
%bx = buffer bf16 32,32
%bs = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%m = acc f32 32,1
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %m %x %s
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the bf16 tile into an f32 acc parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    assert_eq!(m.params.len(), 3);
}

#[test]
fn a_sum_row_compiles_to_the_matrix_unit() {
    let k = Kernel::parse(&reduce_program("32,1", "sum %m %x %s", true)).expect("it parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    assert_eq!(m.params.len(), 3);
}

#[test]
fn a_sum_col_compiles_to_the_gapool() {
    let k = Kernel::parse(&reduce_program("1,32", "sum %m %x %s", true)).expect("it parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    assert_eq!(m.params.len(), 3);
}

#[test]
fn a_max_col_compiles_to_the_gmpool() {
    let k = Kernel::parse(&reduce_program("1,32", "max %m %x", false)).expect("it parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    // The compiler owns one extra page for `max`'s 1.0 `SrcB`.
    assert_eq!(m.params.len(), 2);
}

#[test]
fn a_max_row_compiles_to_the_gmpool_and_the_transposes() {
    let k = Kernel::parse(&reduce_program("32,1", "max %m %x", false)).expect("it parses");
    let m = compile::compile(&k, crate::mir::Target::Blackhole)
        .unwrap_or_else(|e| panic!("it compiles: {e}"));
    assert_eq!(m.params.len(), 2);
}

#[test]
fn a_reduce_is_refused_for_what_the_src_path_cannot_take() {
    use ttStatus as S;
    let case = |what: &str, text: &str, want: S| {
        let err = match Kernel::parse(text) {
            Ok(k) => compile::compile(&k, crate::mir::Target::Blackhole).expect_err(what),
            Err(e) => e,
        };
        assert_eq!(err, want, "{what}");
    };

    // An operand the datapath computed has no page of its own, so the compiler
    // stages it: the fold reads a page the compiler owns. The `neg` is lane
    // work (`f32`), so its result is cast to `tf32` for the `Src` fold.
    let k = Kernel::parse(&reduce_program(
        "32,1",
        "%xf = cast %x to f32\n%n = neg %xf\n%nt = cast %n to tf32\nsum %m %nt %s",
        true,
    ))
    .expect("a negated operand parses");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("a negated operand is staged");
    // The destination is not an accumulator.
    case(
        "a buffer where the accumulator goes",
        &reduce_program("32,1", "sum %bo %x %s", true),
        S::TT_ERROR_REDUCE_ACC,
    );
    // `32,32` has no fold: it is the `matmul` accumulator.
    case(
        "a 32,32 accumulator",
        &reduce_program("32,32", "sum %m %x %s", true),
        S::TT_ERROR_REDUCE_ACC_SHAPE,
    );
    // The scaler must be the operand's dtype: `SrcB` takes the same format.
    case(
        "an f32 tile with a bf16 scaler",
        "\
grid 1,1
%px = param f32 1024
%ps = param bf16 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bs = buffer bf16 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%m = acc f32 1,32
%zero = const f32 0
store 32,32 %m = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %m %x %s
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_REDUCE_DTYPE,
    );
    // 32-bit operands cannot accumulate into a 16-bit `Dst`.
    case(
        "f32 operands into a bf16 accumulator",
        "\
grid 1,1
%px = param f32 1024
%ps = param f32 1024
%out = param f32 1024
%bx = buffer f32 32,32
%bs = buffer f32 32,32
%bo = buffer f32 32,32
copy 32,32 %bx [0] = %px [0]
copy 32,32 %bs [0] = %ps [0]
%m = acc bf16 1,32
%zero = const bf16 0
store 32,32 %m = %zero
load 32,32 %x = %bx [0]
load 32,32 %s = %bs [0]
sum %m %x %s
store 32,32 %bo [0] = %m
copy 32,32 %out [0] = %bo [0]
",
        S::TT_ERROR_REDUCE_DTYPE,
    );
    // The `1,1` fold's machine path is not built: refused loudly, never
    // lowered as something else.
    case(
        "the scalar fold",
        &reduce_program("1,1", "sum %m %x %s", true),
        S::TT_TODO_REDUCE,
    );
}

/// `transpose` is one 32x32 register tile. It compiles for a bf16 value (the
/// 16-bit arm `transpose_tile` uses), and the text form round-trips.
#[test]
fn a_transpose_is_one_tile() {
    const PROGRAM: &str = "\
grid 1,1
%pin = param bf16 1024
%pout = param f32 1024
%bin = buffer bf16 32,32
%bout = buffer f32 32,32
copy 32,32 %bin [0] = %pin [0]
load 32,32 %x = %bin [0]
%y = transpose %x
%z = cast %y to f32
store 32,32 %bout [0] = %z
copy 32,32 %pout [0] = %bout [0]
";
    let k = Kernel::parse(PROGRAM).expect("a bf16 transpose parses");
    let text = k.to_string();
    assert!(text.contains("transpose %x"), "the op round-trips: {text}");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("the bf16 transpose lowers");

    // tt-metal's 32-bit arm: unpack to `Dst` with `transpose_of_faces`, then
    // `transpose_dest_32b<false>` in place.
    const F32: &str = "\
grid 1,1
%pin = param f32 1024
%pout = param f32 1024
%bin = buffer f32 32,32
%bout = buffer f32 32,32
copy 32,32 %bin [0] = %pin [0]
load 32,32 %x = %bin [0]
%y = transpose %x
store 32,32 %bout [0] = %y
copy 32,32 %pout [0] = %bout [0]
";
    let k = Kernel::parse(F32).expect("an f32 transpose parses");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("the f32 transpose lowers");

    // A row is not a square: the op names one whole tile.
    const ROW: &str = "\
grid 1,1
%pin = param bf16 32
%pout = param f32 32
%bin = buffer bf16 1,32
%bout = buffer f32 1,32
copy 1,32 %bin [0] = %pin [0]
load 1,32 %x = %bin [0]
%y = transpose %x
%z = cast %y to f32
store 1,32 %bout [0] = %z
copy 1,32 %pout [0] = %bout [0]
";
    let err = Kernel::parse(ROW).expect_err("a row has no transpose");
    assert_eq!(err, ttStatus::TT_ERROR_TRANSPOSE_OPERAND);
}

/// The fused form is the compiler's alone: the parser does not accept
/// `matmulT` (a program writes `transpose` then `matmul`, and
/// `fuse_matmul_transpose` forms the fused operand), while the printer names it
/// so a dump shows what the machine will do. The fused kernel is one op fewer
/// and mints no transposed page.
#[test]
fn the_fused_matmul_transpose_is_one_op_and_one_page_less() {
    const EXPLICIT: &str = "\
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
    // The language has no word for the fused operand.
    assert!(
        Kernel::parse(&EXPLICIT.replace("matmul %acc %q %kt", "matmulT %acc %q %k")).is_err(),
        "matmulT is not parseable"
    );
    let explicit = Kernel::parse(EXPLICIT).expect("the explicit form parses");
    let fused = crate::fuse_matmul_transpose::fuse_matmul_transpose(&explicit).expect("it fuses");
    assert_eq!(fused.len(), explicit.len() - 1, "the transpose is gone");
    let text = fused.to_string();
    assert!(
        text.contains("matmulT %acc %q %k"),
        "the dump names the fused op: {text}"
    );
    assert!(!text.contains("transpose"), "no transpose is left: {text}");
    // The bf16 transpose lowers on its own; the fused product reads the page
    // the matmul already needed.
    compile::compile(&explicit, crate::mir::Target::Blackhole)
        .expect("the explicit bf16 product is fused before lowering");
    compile::compile(&fused, crate::mir::Target::Blackhole).expect("the fused bf16 product lowers");
}

/// A cb written under one symbolic bound and read under another: nothing
/// proves the two loops trip the same number of times, so some launch leaves
/// one role waiting for a page that is never published. The refusal is the
/// compile-time guarantee `sync_cbs::check_cbs_balanced` gives.
#[test]
fn a_cb_moved_by_two_different_bounds_does_not_compile() {
    const PROGRAM: &str = "\
grid 1,1
%n = param i32 0
%m = param i32 0
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,64
%bo = buffer f32 32,64
%i = loop %n
copy 32,32 %bi [0] = %in [0]
endloop
%j = loop %m
load 32,32 %x = %bi [0]
%y = neg %x
store 32,32 %bo [0] = %y
copy 32,32 %out [0] = %bo [0]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole)
            .expect_err("the two bounds are not comparable"),
        ttStatus::TT_ERROR_CB_UNBALANCED
    );
}

/// The cb operations, the section ends and the `Dst` locks are the compiler's.
/// `sync_cbs`, `add_movers` and `lock_dst` place them after the program is split
/// into its roles, so a word for one is not part of the language at all: it does
/// not parse. The printer still names them, because a dump of the machine
/// representation is not a program.
#[test]
fn a_program_may_not_write_the_compilers_ops() {
    // Words that take no operand.
    for word in [
        "endreader",
        "endcompute",
        "mathlock",
        "mathunlock",
        "packlock",
        "packunlock",
    ] {
        let text = format!(
            "\
grid 1,1
%in = param f32 1024
{word}
"
        );
        assert_eq!(
            Kernel::parse(&text).err(),
            Some(ttStatus::TT_ERROR_PARSE),
            "`{word}` is the compiler's, not the language's"
        );
    }
    // Words that name the cb they move.
    for word in ["wait", "reserve", "push", "pop"] {
        let text = format!(
            "\
grid 1,1
%in = param f32 1024
%out = param f32 1024
%b = buffer f32 32,32
%one = const i32 1
copy 32,32 %b [0] = %in [0]
%i = loop %one
{word} %b 1
endloop
copy 32,32 %out [0] = %b [0]
"
        );
        assert_eq!(
            Kernel::parse(&text).err(),
            Some(ttStatus::TT_ERROR_PARSE),
            "`{word}` is the compiler's, not the language's"
        );
    }
}

/// A collective names the cores that take part, not a remote address: its two
/// spans are the whole of its surface. The pick is a cell or the receiver's own
/// per axis, and a roll's shift is the sender's delta.
#[test]
fn a_collective_names_its_cores() {
    use crate::ir::Extent;
    const PROGRAM: &str = "\
%a = buffer bf16 32,32
%five = const i32 5
%seven = const i32 7
%six = const i32 6
%two = const i32 2
%one = const i32 1
%neg = const i32 -2
%gx = const i32 8
%gy = const i32 8
%zero = const i32 0
expand %a [%zero] [%one] <%five..%seven, ..> from <%six, ..>
roll %a <.., %two..%six> by [%one, %neg]
grid %gx,%gy
";
    let k = Kernel::parse(PROGRAM).expect("the collective parses");
    assert_eq!(k.to_string(), PROGRAM, "the text form round-trips");

    let mut expands = 0;
    let mut rolls = 0;
    for (_, op) in k.ops() {
        match *op {
            Op::Expand { span, from, .. } => {
                expands += 1;
                assert!(matches!(span.x, Extent::Range(..)), "five to seven");
                assert!(matches!(span.y, Extent::Whole), "and every row");
                assert!(matches!(from.x, Extent::At(_)), "from one column");
                assert!(matches!(from.y, Extent::Whole), "at the same row");
            }
            Op::Roll { span, by, .. } => {
                rolls += 1;
                assert!(matches!(span.x, Extent::Whole), "every column");
                assert!(matches!(span.y, Extent::Range(..)), "rows two to six");
                assert_eq!(k.const_i32(by[0]), Some(1));
                assert_eq!(k.const_i32(by[1]), Some(-2), "the sign survives");
            }
            _ => {}
        }
    }
    assert_eq!((expands, rolls), (1, 1), "both ops are in the program");
}

/// A collective that moves nothing, or that names an operand which is not a
/// buffer, is refused when the program is read.
#[test]
fn a_collective_that_moves_nothing_is_refused() {
    use ttStatus as S;
    let refused = |text: &str| Kernel::parse(text).expect_err("the program is refused");
    let program =
        |body: &str| format!("%a = buffer bf16 32,32\n%p = param bf16 1024\n{body}\ngrid 8,8\n");

    // `..` on every axis is the receiver's own page: the pick is not narrower
    // than the span, so no axis fans out.
    assert_eq!(
        refused(&program("expand %a [0] [1] <5..7, ..> from <.., ..>")),
        S::TT_ERROR_EXPAND_PICK,
        "a pick that is `..` everywhere is not a leader set"
    );
    // A range in the pick has no meaning: a pick axis is one cell or `..`.
    assert_eq!(
        refused(&program("expand %a [0] [1] <5..7, ..> from <5..7, ..>")),
        S::TT_ERROR_EXPAND_PICK,
        "a pick is a cell or the receiver's own, never a run"
    );
    // A pinned axis names one cell, so both sides must name the same one.
    assert_eq!(
        refused(&program("expand %a [0] [1] <5..7, 6> from <6, 8>")),
        S::TT_ERROR_EXPAND_PICK,
        "the pick must lie in the span"
    );
    // A shift of zero is not a movement.
    assert_eq!(
        refused(&program("roll %a <.., ..> by [0, 0]")),
        S::TT_ERROR_ROLL_SHIFT,
        "a roll of nothing is refused"
    );
    // Both collectives move a buffer: a parameter has no cores to fan out from.
    assert_eq!(
        refused(&program("expand %p [0] [1] <.., ..> from <0, 0>")),
        S::TT_ERROR_NOT_A_BUFFER,
        "a parameter is not an L1 buffer"
    );
    assert_eq!(
        refused(&program("roll %p <.., ..> by [1, 0]")),
        S::TT_ERROR_NOT_A_BUFFER,
        "a parameter is not an L1 buffer"
    );
}

/// An unnamed constant is printed as its own literal, in its own dtype.
///
/// Every pass that rebuilds the op list drops the user's names, so the IR the
/// printer shows *after* a pass is the unnamed form. The reference of a
/// constant used to be printed with `const_i32(..).unwrap_or_default()`, which
/// is `None` for every f32 constant: `0`, `0.5` and `1e-6` all printed `0`.
/// That is the class bug C6 hid in (`%ones = add %accf %zero` instead of
/// `%unit`: every use of an f32 constant read `0` in the post-pass IR).
#[test]
fn an_unnamed_constant_prints_its_own_literal() {
    const PROGRAM: &str = "\
grid 1,1
%p = param f32 1024
%b = buffer f32 32,32
%zero = const f32 0
%half = const f32 0.5
%eps = const f32 0.000001
%n = const i32 3
copy 32,32 %b [0] = %p [0]
load 32,32 %x = %b [0]
%y = mul %x %half
%z = add %y %eps
%w = mul %z %zero
";
    let mut k = Kernel::parse(PROGRAM).expect("the constants parse");
    k.names.clear();
    let text = k.to_string();
    let line = |needle: &str| {
        text.lines()
            .find(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("no `{needle}` line:\n{text}"))
            .to_owned()
    };
    assert!(
        line("= mul %").ends_with(" 0.5"),
        "an f32 0.5 use prints 0.5, not 0: {text}"
    );
    assert!(
        line("= add %").ends_with(" 0.000001"),
        "an f32 1e-6 use prints its f32 image, not 0: {text}"
    );
    assert!(
        text.lines()
            .filter(|l| l.contains("= mul %"))
            .any(|l| l.ends_with(" 0.0")),
        "an f32 0.0 use prints 0.0: {text}"
    );
}

/// A copy's span names the cores whose L1 holds the cb page, and it
/// round-trips: the whole-grid form is implicit, every narrower one is printed.
#[test]
fn a_copy_span_round_trips() {
    const PROGRAM: &str = "\
%in = param f32 1024
%b0 = buffer f32 32,32
%x = grid.x
%y = grid.y
copy 32,32 %b0 [0] cores <0, ..> = %in [%x]
copy 32,32 %b0 [0] cores <1..3, %y> = %in [%x]
copy 32,32 %b0 [0] = %in [%x]
grid 4,2
";
    let k = Kernel::parse(PROGRAM).expect("a spanned copy parses");
    let text = k.to_string();
    assert!(
        text.contains("cores <0, ..>") && text.contains("cores <1..3, %"),
        "a narrowed span round-trips: {text}"
    );
    // The whole-grid span is every core, so it is left implicit: exactly two
    // of the three copies print a `cores` clause.
    assert_eq!(text.matches(" cores <").count(), 2, "{text}");
    k.verify().expect("a spanned copy verifies");
}

#[test]
fn an_accumulator_is_a_tile_or_a_block_of_tiles() {
    // A `Dst` region is one tile; a block of tiles is a block of regions, which
    // is what `out_subblock_h x out_subblock_w` and tt-lang's `ttl.block` are.
    for shape in [
        "32,32", "1,32", "32,1", "1,1", "64,64", "64,32", "32,64", "96,64",
    ] {
        let text = format!("%a = acc f32 {shape}\ngrid 1,1\n");
        Kernel::parse(&text).unwrap_or_else(|e| panic!("{shape} is an accumulator: {e}"));
    }
    // Not tiles: not a multiple of 32, or a shape that is not tile-aligned.
    for shape in ["16,16", "33,32", "32,33"] {
        let text = format!("%a = acc f32 {shape}\ngrid 1,1\n");
        let err = Kernel::parse(&text).expect_err(shape);
        assert_eq!(err, ttStatus::TT_ERROR_ACC_SHAPE, "{shape}");
    }
    // More tiles than the 32-bit `Dst` file holds: a band, spilled by the
    // program into `interm`, not one accumulator.
    for shape in ["128,128", "64,160"] {
        let text = format!("%a = acc f32 {shape}\ngrid 1,1\n");
        let err = Kernel::parse(&text).expect_err(shape);
        assert_eq!(err, ttStatus::TT_ERROR_DST_SLOTS_EXHAUSTED, "{shape}");
    }
}

/// The console programme that wedges the card (`tests/e2e.rs`'s
/// `a_narrow_multiply_keeps_every_element`): a tile times a row, one page each.
/// This prints each core's pages per cb, so an unbalanced circular-buffer operation is visible
/// without a launch.
#[test]
fn probe_a_narrow_multiply_page_traffic() {
    const PROGRAM: &str = "\
grid 1,1
%pr = param tf32 1024
%pn = param tf32 1024
%out = param f32 1024
%br = buffer tf32 32,32
%bn = buffer tf32 32,32
%bo = buffer f32 32,32
copy 32,32 %br [0] = %pr [0]
copy 32,32 %bn [0] = %pn [0]
load 32,32 %r = %br [0]
load 1,32 %n = %bn [0]
%y = mul %r %n
%yf = cast %y to f32
store 32,32 %bo [0] = %yf
copy 32,32 %out [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("parses");
    k.verify().expect("verifies");
    let _module = compile::compile(&k, crate::mir::Target::Blackhole).expect("compiles");
}

/// A staging page is freed by `CbPop`, and `2e0287a` shares it only because
/// that pop is ordered after the read. `encode` makes the pop wait for both
/// unpackers before it acks the page; without those waits the next value's
/// `CbReserve` can overwrite a page an `UNPACR` is still reading.
#[test]
fn a_staging_page_is_acked_only_after_both_unpackers_drain() {
    use crate::ir::DType;
    use crate::mir::{Cb, CbInfo, Core, MachineKernel, MirOp};
    use tt_isa::arch::blackhole::backend::{Before, wait_for_unpacker0, wait_for_unpacker1};

    let mut popped = MachineKernel::default();
    popped.cbs.push(CbInfo::unplaced(DType::F32, [32, 32], 1));
    popped.push(Core::Unpack, MirOp::CbPop { cb: Cb(0), n: 1 });
    let pop_words = crate::encode::encode(&popped, false)
        .expect("the pop encodes")
        .words()
        .expect("one program per role")[1]
        .clone();

    let mut waited = MachineKernel::default();
    waited.cbs.push(CbInfo::unplaced(DType::F32, [32, 32], 1));
    waited.push(Core::Unpack, MirOp::CbWait { cb: Cb(0), n: 1 });
    let wait_words = crate::encode::encode(&waited, false)
        .expect("the wait encodes")
        .words()
        .expect("one program per role")[1]
        .clone();

    let unpacker0 = wait_for_unpacker0(Before::EVERYTHING)
        .expect("a stallwait")
        .ttinsn_word()
        .expect("a Tensix word");
    let unpacker1 = wait_for_unpacker1(Before::EVERYTHING)
        .expect("a stallwait")
        .ttinsn_word()
        .expect("a Tensix word");
    let at0 = pop_words
        .iter()
        .position(|&word| word == unpacker0)
        .expect("the pop waits for unpacker 0");
    let at1 = pop_words
        .iter()
        .position(|&word| word == unpacker1)
        .expect("the pop waits for unpacker 1");
    assert_eq!(at1, at0 + 1, "the two unpacker waits are adjacent");
    assert!(
        !wait_words.contains(&unpacker0) && !wait_words.contains(&unpacker1),
        "a wait does not free a page, so it needs no drain"
    );

    // Quasar orders the same read with `tensix_sync` (a store to and read of
    // the PC buffer) before the pop.
    let mut asm = crate::riscv::Asm::default();
    crate::riscv::coprocessor_done_quasar(&mut asm);
    let sync = asm.finish().expect("the sync assembles");
    let quasar = crate::encode::quasar_programs(&popped).expect("the pop encodes for Quasar");
    assert!(
        quasar
            .unpack
            .windows(sync.len())
            .any(|window| window == sync),
        "the Quasar pop retires its queued reads with tensix_sync"
    );
}

/// The reproducer for a conditional bound computed inside the enclosing loop:
/// the reader's copy, the compute body and the writer's copy all trip on
/// `%c = (j < nh) ? 1 : 0`. The three segments each get their own copy of the
/// inner loop, so the splitter's bound identity must survive the copy; before
/// `Sig::Induction` it did not, and `check_cbs_balanced` refused a legal body.
#[test]
fn a_conditional_bound_inside_the_enclosing_loop_compiles() {
    const PROGRAM: &str = "\
grid 1,1
%px = param f32 1024
%po = param f32 1024
%bx = buffer f32 32,32
%bo = buffer f32 32,32
%zero = const f32 0
%nh = const i32 32
%one = const i32 1
%izero = const i32 0
%per = const i32 1
%j = loop %per
%isheadb = cmplt %j %nh
%c = sel %isheadb %one %izero
%l = loop %c
copy 32,32 %bx [0] = %px [0]
load 32,32 %x = %bx [0]
%y = add %x %zero
store 32,32 %bo [0] = %y
copy 32,32 %po [0] = %bo [0]
endloop
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("the conditional bound is one bound in every segment");
}

/// Every parameter page index must lie inside the parameter's declared pages.
/// `rope_cache_append` declared its key/value tensors as a value count (`1024`
/// elements, one tile page) while addressing a 32-page grid, so the index
/// reached page 31 of a one-page tensor. The check must name the parameter and
/// both counts.
#[test]
fn a_page_index_past_the_parameter_is_refused() {
    const PROGRAM: &str = "\
grid 1,1
%pk = param bf16 1024
%pv = param bf16 1024
%bo = buffer bf16 32,32
%n = const i32 32
%i = loop %n
copy 32,32 %bo [0] = %pk [%i]
copy 32,32 %pv [%i] = %bo [0]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole)
            .expect_err("a one-page tensor addressed as 32 pages"),
        ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW,
        "the declaration and the index are compared"
    );
}

/// A page index over the tile grid is **verified**, not skipped: the band
/// kernel's base is `%site * pages`, and a constant `grid` line bounds the
/// coordinate. One page too few is a compile-time refusal.
#[test]
fn a_grid_coordinate_page_index_is_checked_against_the_declaration() {
    const PROGRAM: &str = "\
grid 2,1
%px = param f32 1024
%po = param f32 2048
%bo = buffer f32 32,32
%x = grid.x
copy 32,32 %bo [0] = %px [%x]
copy 32,32 %po [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole)
            .expect_err("page 1 of a one-page tensor"),
        ttStatus::TT_ERROR_PARAM_OFFSET_OVERFLOW,
        "a tile coordinate is a known interval, so the index is proved"
    );
}

/// An index whose bound is not exact is **not** refused, even when the loose
/// bound crosses the declaration: two tile coordinates summed are individually
/// known but their sum's end is not the sum's end (one site's `%x` is not the
/// other's). The check skips what it cannot decide instead of refusing a
/// program that never leaves its tensor.
#[test]
fn an_inexact_page_index_over_its_pages_is_skipped_not_refused() {
    const PROGRAM: &str = "\
grid 2,1
%px = param f32 2048
%po = param f32 2048
%bo = buffer f32 32,32
%x = grid.x
%y = add %x %x
copy 32,32 %bo [0] = %px [%y]
copy 32,32 %po [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("an inexact bound is skipped, not refused");
}

/// The same body with a 32-page declaration is inside its tensor: the loop
/// induction folds to its last trip, and its step is folded in too.
#[test]
fn a_page_index_inside_a_thirty_two_page_tensor_compiles() {
    const PROGRAM: &str = "\
grid 1,1
%pk = param bf16 32768
%pv = param bf16 32768
%bo = buffer bf16 32,32
%n = const i32 32
%step = const i32 1
%i = loop %n
%o = mul %i %step
copy 32,32 %bo [0] = %pk [%o]
copy 32,32 %pv [%o] = %bo [0]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    compile::compile(&k, crate::mir::Target::Blackhole)
        .expect("a 32-page tensor's index reaches page 31");
}

/// A run-time trip count names no maximum page, so the index is left to the
/// runtime address and the program still compiles.
#[test]
fn an_unfolded_page_index_is_left_alone() {
    const PROGRAM: &str = "\
grid 1,1
%n = param i32 0
%pk = param bf16 32768
%pv = param bf16 32768
%bo = buffer bf16 32,32
%i = loop %n
copy 32,32 %bo [0] = %pk [%i]
copy 32,32 %pv [%i] = %bo [0]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    compile::compile(&k, crate::mir::Target::Blackhole).expect("a run-time index is not refused");
}

/// A writer copy whose cb page is a run-time value, of a cb the loop's compute
/// role also reads. The page is not the refusal (the request adds `index *
/// page_bytes`, so `%bo [%k]` drains the page it names); the two consumer roles
/// on one circular buffer are (`dataflow_api.h::cb_wait_front`/`cb_pop_front`
/// advance one `pages_acked` word). The writer's page must be published to its
/// own cb.
#[test]
fn a_dynamic_writer_cb_page_reaches_the_deadlock_model() {
    const PROGRAM: &str = "\
grid 1,1
%in = param f32 2048
%out = param f32 2048
%bi = buffer f32 32,32
%bo = buffer f32 32,128
%zero = const f32 0
%c2 = const i32 2
%i = loop %c2
copy 32,32 %bi [0] = %in [%i]
load 32,32 %x = %bi [0]
%y = add %x %zero
store 32,32 %bo [%i] = %y
load 32,32 %z = %bo [%i]
%w = add %z %zero
%k = add %i %c2
store 32,32 %bo [%k] = %w
copy 32,32 %out [%i] = %bo [%k]
endloop
";
    let k = Kernel::parse(PROGRAM).expect("the program parses");
    assert_eq!(
        compile::compile(&k, crate::mir::Target::Blackhole)
            .expect_err("two consumer roles on one cb"),
        ttStatus::TT_ERROR_CB_BLOCK
    );
}

/// A tile loaded from a cb and a `transpose` of another cb's tile, subtracted:
/// the two operands must live in different `Dst` rows.
///
/// `qwen`'s fused linear-attention body computes
/// `delta[r] = (transpose(v[r]) - mk[r]) * beta` four times in one unrolled
/// walk, and on card `delta[r]` comes out exactly zero for the first three.
/// The program text names three distinct values; this gate reads the lowered
/// machine code and refuses a `sub` whose two operands were placed in the same
/// `Dst` row (the only way `v - mk` is exactly `0` while both are not).
#[test]
fn a_transpose_and_a_loaded_tile_do_not_share_one_dst_row() {
    const PROGRAM: &str = "\
grid 1,1
%pa = param f32 4096
%pb = param f32 4096
%po = param f32 4096
%bs = buffer f32 32,128
%bv = buffer f32 32,128
%bo = buffer f32 32,32
%acc = acc f32 32,1
%zero = const f32 0
%sc = const f32 0.5
copy 32,32 %bs [0] = %pb [0]
store 32,32 %acc = %zero
store 32,32 %bs [0] = %acc
load 32,32 %s = %bs [0]
copy 32,32 %bv [0] = %pa [0]
load 32,32 %v = %bv [0]
%t = transpose %v
%d = sub %t %s
%r = mul %d %sc
store 32,32 %bo [0] = %r
copy 32,32 %po [0] = %bo [0]
";
    let k = Kernel::parse(PROGRAM).expect("the sub parses");
    let k = crate::unroll::unroll(&k).expect("unroll");
    let k = crate::unfold::unfold(&k).expect("unfold");
    let k = crate::fuse_matmul_transpose::fuse_matmul_transpose(&k).expect("transpose");
    let mut k = crate::mover::add_movers(&k).expect("movers");
    k.sync_cbs().expect("cbs");
    crate::lock_dst::lock_dst(&mut k).expect("dst locks");
    k.verify().expect("the virtual program verifies");
    let mut m = k.lower().expect("lower");
    crate::compile::passes(&mut m).expect("machine passes");
    let text = format!("{m}");
    println!("{text}");
    // The element-wise `sub` is `sfpload a <- dstX`, `sfpload b <- dstY`,
    // `fsub`. Both operands are tiles, so they must name different rows.
    let lines: Vec<&str> = text.lines().collect();
    let mut checked = 0;
    for (i, line) in lines.iter().enumerate() {
        if !line.contains("math: fsub ") {
            continue;
        }
        let mut dsts = Vec::new();
        for back in 1..=6 {
            if let Some(rest) = lines[i - back].split("<- dst").nth(1)
                && lines[i - back].contains("sfpload")
            {
                let row: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                dsts.push(row);
            }
        }
        dsts.sort();
        dsts.dedup();
        assert_eq!(
            dsts.len(),
            2,
            "the two `sub` operands read distinct Dst rows: {:?}\n{text}",
            &lines[i.saturating_sub(6)..=i]
        );
        checked += 1;
    }
    assert!(checked >= 1, "the program lowers to a `sub`: {text}");
}
