// Dst-capacity bound probe (owner order 2026-11-25).
//
// Verbatim copy of zyx2 `9cda25ef`
// `examples/qwen3.8-27b-tenstorrent/src/q4_0.rs::gemm4_prefill_blocked_program`
// (`crate::band::` paths localized; `extent`/`prologue` verbatim from
// `src/band.rs`; `BLOCKS_PER_PAGE`/`BLOCKS_PER_SCALE_PAGE` from `q4_0.rs`).
// Pins the slot math on the exact wall-scale body: each `%acc{m}_{j}` is
// one loop-carried segment across the whole `%k` walk, so 32/64 live sums
// cannot fit the hardware's 8 f32 Dst slots. Kept as the bound's
// regression test: a future allocator change must keep refusing these
// shapes with exactly `TT_ERROR_DST_SLOTS_EXHAUSTED`.

const BLOCKS_PER_PAGE: usize = 8;
const BLOCKS_PER_SCALE_PAGE: usize = 32;
const MAX_X: usize = 12;
const MAX_Y: usize = 10;

fn extent(items: usize) -> (usize, usize) {
    assert!(items > 0, "a band launch covers at least one work item");
    let x = items.min(MAX_X);
    let y = items.div_ceil(x).min(MAX_Y);
    (x, y)
}

fn prologue(items: usize, (nx, ny): (usize, usize)) -> Vec<String> {
    let sites = nx * ny;
    assert!(nx > 0 && ny > 0 && sites >= 1, "a band launch has a site");
    vec![
        format!("%nx = const i32 {nx}"),
        format!("%sites = const i32 {sites}"),
        "%one = const i32 1".into(),
        "%izero = const i32 0".into(),
        "%gx = grid.x".into(),
        "%gy = grid.y".into(),
        "%srow = mul %gy %nx".into(),
        "%site = add %srow %gx".into(),
        format!("%nitems = const i32 {items}"),
        "%base = div %nitems %sites".into(),
        "%rem = mod %nitems %sites".into(),
        "%lt = cmplt %site %rem".into(),
        "%binc = sel %lt %one %izero".into(),
        "%per = add %base %binc".into(),
        "%bst0 = mul %base %site".into(),
        "%bmn = sel %lt %site %rem".into(),
        "%start = add %bst0 %bmn".into(),
    ]
}

fn blocked_program(k_blocks: usize, n_tiles: usize, tokens: usize, n_sub: usize) -> String {
    assert!(k_blocks > 0, "a chunk GEMM needs at least one K-block");
    assert!(
        n_tiles > 0 && n_tiles % BLOCKS_PER_PAGE == 0,
        "{n_tiles} output tiles are not whole page groups"
    );
    assert!(tokens > 0, "a prefill has at least one token tile");
    assert!(
        n_sub > 0 && n_sub <= 4,
        "a blocked site holds 1..=4 accumulators, not {n_sub}"
    );
    assert!(
        n_sub <= 4 && n_tiles % n_sub == 0,
        "{n_sub} does not divide {n_tiles} tiles"
    );
    let blocks = n_tiles / n_sub;
    let (nx, ny) = extent(blocks);
    let spn = k_blocks.div_ceil(BLOCKS_PER_SCALE_PAGE);
    let groups = n_tiles / BLOCKS_PER_PAGE;
    let mut text = String::new();
    let mut w = |line: String| {
        text.push_str(&line);
        text.push('\n');
    };
    w(format!("grid {nx},{ny}"));
    w(format!("%pa = param bf16 {}", tokens * k_blocks * 1024));
    w(format!("%pn = param i32 {}", groups * k_blocks * 1024));
    w(format!("%ps = param f32 {}", n_tiles * spn * 1024));
    w(format!("%pc = param f32 {}", tokens * n_tiles * 1024));
    for j in 0..n_sub {
        w(format!("%bw{j} = buffer bf16 32,32"));
    }
    w("%ba = buffer bf16 32,32".into());
    w("%bn = buffer i32 32,32".into());
    w("%bs = buffer f32 32,32".into());
    w("%bo = buffer f32 32,32".into());
    for m in 0..tokens {
        for j in 0..n_sub {
            w(format!("%acc{m}_{j} = acc f32 32,32"));
        }
    }
    w("%zero = const f32 0".into());
    w("%eight = const f32 8".into());
    w("%c15 = const i32 15".into());
    w("%c32 = const i32 32".into());
    w("%c4 = const i32 4".into());
    w(format!("%cnsub = const i32 {n_sub}"));
    w(format!("%tpp = const i32 {}", BLOCKS_PER_PAGE));
    w(format!("%nkb = const i32 {k_blocks}"));
    w(format!("%ntiles = const i32 {n_tiles}"));
    w(format!("%spn = const i32 {spn}"));
    for j in 0..n_sub {
        w(format!("%cj{j} = const i32 {j}"));
    }
    for m in 0..tokens {
        w(format!("%koff{m} = const i32 {}", m * k_blocks));
        w(format!("%mtile{m} = const i32 {}", m * n_tiles));
    }
    for line in prologue(blocks, (nx, ny)) {
        w(line);
    }
    w("%s = loop %per".into());
    w("  %blk = add %start %s".into());
    w("  %t0 = mul %blk %cnsub".into());
    w("  %g = div %t0 %tpp".into());
    w("  %pgn = mul %g %nkb".into());
    w("  %field0 = mod %t0 %tpp".into());
    for j in 0..n_sub {
        w(format!("  %fld{j} = add %field0 %cj{j}"));
        w(format!("  %sh{j} = mul %fld{j} %c4"));
        w(format!("  %tile{j} = add %t0 %cj{j}"));
        w(format!("  %sabs{j} = mul %tile{j} %spn"));
    }
    for m in 0..tokens {
        for j in 0..n_sub {
            w(format!("  store 32,32 %acc{m}_{j} = %zero"));
        }
    }
    w("  %k = loop %nkb".into());
    w("    %page = add %pgn %k".into());
    w("    copy 32,32 %bn [0] = %pn [%page]".into());
    w("    load 32,32 %w = %bn [0]".into());
    w("    %hi = div %k %c32".into());
    w("    %lo = mod %k %c32".into());
    for j in 0..n_sub {
        w(format!("    %q{j} = bitshiftright %w %sh{j}"));
        w(format!("    %nint{j} = bitand %q{j} %c15"));
        w(format!("    %fi{j} = cast %nint{j} to f32"));
        w(format!("    %d{j} = sub %fi{j} %eight"));
        w(format!("    %sr{j} = add %sabs{j} %hi"));
        w(format!("    %srb{j} = mul %sr{j} %c32"));
        w(format!("    %sidx{j} = add %srb{j} %lo"));
        w(format!("    copy 1,32 %bs [0] = %ps [%sidx{j}]"));
        w(format!("    load 1,32 %scl{j} = %bs [0]"));
        w(format!("    %dt{j} = cast %d{j} to tf32"));
        w(format!("    %sclt{j} = cast %scl{j} to tf32"));
        w(format!("    %rt{j} = mul %dt{j} %sclt{j}"));
        w(format!("    %r{j} = cast %rt{j} to f32"));
        w(format!("    %v{j} = cast %r{j} to bf16"));
        w(format!("    store 32,32 %bw{j} [0] = %v{j}"));
    }
    for m in 0..tokens {
        w(format!("    %ap{m} = add %k %koff{m}"));
        w(format!("    copy 32,32 %ba [0] = %pa [%ap{m}]"));
        w(format!("    load 32,32 %a{m} = %ba [0]"));
        for j in 0..n_sub {
            w(format!("    load 32,32 %b{m}_{j} = %bw{j} [0]"));
            w(format!("    matmul %acc{m}_{j} %a{m} %b{m}_{j}"));
        }
    }
    w("  endloop".into());
    for m in 0..tokens {
        for j in 0..n_sub {
            w(format!("  %ct{m}_{j} = add %mtile{m} %tile{j}"));
            w(format!("  %o{m}_{j} = add %acc{m}_{j} %zero"));
            w(format!("  store 32,32 %bo [0] = %o{m}_{j}"));
            w(format!("  copy 32,32 %pc [%ct{m}_{j}] = %bo [0]"));
        }
    }
    w("endloop".into());
    text
}

/// The transcription carries the exact retarget structure: the same
/// assertions zyx2's `blocked_text_is_outer_k_with_unrolled_tokens` pins
/// (outer `%k`, token-unrolled consume, spill after the walk, ffn_gate
/// grid), so a drift between this copy and `q4_0.rs` fails here, loudly,
///
/// not as a wrong slot count.
#[test]
fn dstproof_transcription_is_the_retarget() {
    let tokens = 2usize;
    let n_sub = 2usize;
    let text = blocked_program(16, 16, tokens, n_sub);
    assert!(!text.contains("%m = loop"), "no token loop: {text}");
    assert!(text.contains("%k = loop"), "outer %k loop: {text}");
    assert!(text.contains("load 32,32 %b0_0 = %bw0 [0]"), "{text}");
    assert!(!text.contains("%slot"), "{text}");
    assert!(!text.contains("%bk"), "{text}");
    assert_eq!(text.matches("matmul ").count(), tokens * n_sub, "{text}");
    let walk_end = text.find("  endloop").expect("the walk's end");
    let first_spill = text.find("store 32,32 %bo [0] = %o0_0").expect("a spill");
    assert!(walk_end < first_spill, "spill follows the walk: {text}");
    assert_eq!(
        text.matches("copy 32,32 %pc [").count(),
        tokens * n_sub,
        "{text}"
    );
    let gate = blocked_program(160, 544, 32, 2);
    assert!(gate.starts_with("grid 12,10\n"), "{gate}");
    assert!(!gate.contains("%m = loop"), "{gate}");
}

/// Wall scale, n_sub = 2: 64 token-tile accs live across the whole `%k`
/// walk against 8 hardware f32 Dst slots. Must refuse, exactly, loudly.
#[test]
fn dstproof_wall_n2_is_dst_slots_exhausted() {
    let text = blocked_program(160, 544, 32, 2);
    let k = crate::ir::Kernel::parse(&text).expect("the blocked program parses");
    let err = crate::compile::compile(&k).expect_err("64 live accs cannot fit 8 Dst slots");
    assert_eq!(
        err,
        crate::status::ttStatus::TT_ERROR_DST_SLOTS_EXHAUSTED,
        "{err}"
    );
}

/// Wall scale, n_sub = 1: 32 live accs. Must refuse with the same reason.
#[test]
fn dstproof_wall_n1_is_dst_slots_exhausted() {
    let text = blocked_program(160, 544, 32, 1);
    let k = crate::ir::Kernel::parse(&text).expect("the blocked program parses");
    let err = crate::compile::compile(&k).expect_err("32 live accs cannot fit 8 Dst slots");
    assert_eq!(
        err,
        crate::status::ttStatus::TT_ERROR_DST_SLOTS_EXHAUSTED,
        "{err}"
    );
}

/// Small shape stays green: the refusal is capacity, not the body.
#[test]
fn dstproof_small_compiles() {
    let text = blocked_program(16, 16, 1, 1);
    let k = crate::ir::Kernel::parse(&text).expect("the blocked program parses");
    crate::compile::compile(&k).expect("one live acc fits");
}
