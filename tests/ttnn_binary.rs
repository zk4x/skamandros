// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Our compiled row against tt-metal's compiled row: the Tensix instruction
//! streams are asserted equal, word for word.
//!
//! The reference is the ELF ttnn itself produced for this row on ttsim
//! (`TT_METAL_CACHE` `.../bmm_large_block_zm_fused_bias_activation/<hash>/`),
//! disassembled by the same `riscv-tt-elf-objdump` that decoded its inline
//! `.ttinsn`s. `tests/fixtures/ttnn/*.ttwords` hold exactly the words that
//! disassembly prints as Tensix instructions, in program order; the fixture's
//! README names the cache directory and the extraction command.
//!
//! The comparison is the Tensix stream, not the whole `.text`: the two
//! compilers link different RISC-V scaffolding (CRT, calling convention, loop
//! form), while the Tensix instructions are the kernel and must be identical.
//! The two mover kernels are not compared here — tt-metal's movers are pure
//! RISC-V (no Tensix word in any of the three mover ELFs), so there is no
//! instruction stream of this kind to hold equal.

use skamandros::compile;
use skamandros::kernel::Kernel;
use skamandros::kernel::Target;

/// tt-metal's `trisc0` (unpack).
const UNPACK: &str = include_str!("fixtures/ttnn/unpack.ttwords");
/// tt-metal's `trisc1` (math).
const MATH: &str = include_str!("fixtures/ttnn/math.ttwords");
/// tt-metal's `trisc2` (pack).
const PACK: &str = include_str!("fixtures/ttnn/pack.ttwords");

fn fixture(text: &str) -> Vec<u32> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            u32::from_str_radix(line.trim(), 16)
                .unwrap_or_else(|e| panic!("fixture word {line:?}: {e}"))
        })
        .collect()
}

/// `programs/tt_metal_mcast_bmm.ir` at the benchmark row's own tiling:
/// 640 x 1536 x 1536, `out_subblock 2x4`, `in0_block_w 4`, 12x10 grid — the
/// tiling `the_benchmark_row_runs_at_its_own_tiling` compiles and the ttnn
/// reference binary was produced for. The substitutions are that test's
/// `mcast_bmm_tiled(2, 4, 4, 2, 4, 1, 1)` followed by its dtype rewrite, with
/// the row's constants written out (no `SKAM_DEPTH`/`SKAM_ODEPTH` override).
fn row_program() -> String {
    let (obh, obw, kb, sbh, sbw, nobh, nobw) = (2u32, 4u32, 4u32, 2u32, 4u32, 1u32, 1u32);
    let (nisub, njsub) = (obh / sbh, obw / sbw);
    let (pm, pn) = (obh * nobh, obw * nobw);
    let depth = 2u32;
    let (a_cb, b_cb) = (depth * obh * kb, depth * obw * kb);
    let od = 1u32;
    let out_block = obh * obw;
    let in_pages = out_block;
    let (ah, aw) = (sbh * 32, sbw * 32);
    let bk = kb * 32;
    let (m, n, k) = (640usize, 1536usize, 1536usize);
    include_str!("../programs/tt_metal_mcast_bmm.ir")
        .replace("%pm = const i32 64", &format!("%pm = const i32 {pm}"))
        .replace("%pn = const i32 128", &format!("%pn = const i32 {pn}"))
        .replace("%obh = const i32 2", &format!("%obh = const i32 {obh}"))
        .replace("%obw = const i32 4", &format!("%obw = const i32 {obw}"))
        .replace("%kb = const i32 4", &format!("%kb = const i32 {kb}"))
        .replace(
            "%depth = const i32 2",
            &format!("%depth = const i32 {depth}"),
        )
        .replace("%sbh = const i32 2", &format!("%sbh = const i32 {sbh}"))
        .replace("%sbw = const i32 4", &format!("%sbw = const i32 {sbw}"))
        .replace(
            "%nisub = const i32 1",
            &format!("%nisub = const i32 {nisub}"),
        )
        .replace(
            "%njsub = const i32 1",
            &format!("%njsub = const i32 {njsub}"),
        )
        .replace("%nobh = const i32 1", &format!("%nobh = const i32 {nobh}"))
        .replace("%nobw = const i32 1", &format!("%nobw = const i32 {nobw}"))
        .replace(
            "%apages = const i32 8",
            &format!("%apages = const i32 {}", obh * kb),
        )
        .replace(
            "%bpages = const i32 16",
            &format!("%bpages = const i32 {}", obw * kb),
        )
        .replace(
            "%ba = buffer bf16 32,512",
            &format!("%ba = buffer bf16 32,{}", 32 * a_cb),
        )
        .replace(
            "%bb = buffer bf16 32,1024",
            &format!("%bb = buffer bf16 32,{}", 32 * b_cb),
        )
        .replace(
            "%interm = buffer bf16 32,256",
            &format!("%interm = buffer bf16 32,{}", 32 * in_pages),
        )
        .replace(
            "%bc = buffer bf16 32,256",
            &format!("%bc = buffer bf16 32,{}", 32 * out_block * od),
        )
        .replace(
            "%acc = acc bf16 64,128",
            &format!("%acc = acc bf16 {ah},{aw}"),
        )
        .replace(
            "store 64,128 %acc = %zero",
            &format!("store {ah},{aw} %acc = %zero"),
        )
        .replace("store 64,128 %interm", &format!("store {ah},{aw} %interm"))
        .replace("store 64,128 %bc", &format!("store {ah},{aw} %bc"))
        .replace(
            "load 64,128 %acc = %interm",
            &format!("load {ah},{aw} %acc = %interm"),
        )
        .replace("load 64,256 %sa", &format!("load {ah},{bk} %sa"))
        .replace("load 64,256 %am", &format!("load {ah},{bk} %am"))
        .replace("load 64,256 %al", &format!("load {ah},{bk} %al"))
        .replace("load 256,128 %sb", &format!("load {bk},{aw} %sb"))
        .replace("load 256,128 %bm", &format!("load {bk},{aw} %bm"))
        .replace("load 256,128 %bl", &format!("load {bk},{aw} %bl"))
        .replace(
            "%pa = param bf16 983040",
            &format!("%pa = param bf8 {}", m * k),
        )
        .replace(
            "%pw = param bf16 2359296",
            &format!("%pw = param bf8 {}", n * k),
        )
        .replace(
            "%pc = param bf16 983040",
            &format!("%pc = param bf8 {}", m * n),
        )
        .replace("%pa = param bf16", "%pa = param bf8")
        .replace("%pw = param bf16", "%pw = param bf8")
        .replace("%pc = param bf16", "%pc = param bf8")
        .replace("%ba = buffer bf16", "%ba = buffer bf8")
        .replace("%bb = buffer bf16", "%bb = buffer bf8")
        .replace("%bc = buffer bf16", "%bc = buffer bf8")
}

/// Both streams are Tensix instructions in execution order, so the assertion is
/// equality; a difference is reported as the first differing word with four
/// words of context on each side, because the streams run to hundreds of words.
fn assert_same_stream(role: &str, ours: &[u32], theirs: &[u32]) {
    let at = ours
        .iter()
        .zip(theirs)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| ours.len().min(theirs.len()));
    if at == ours.len() && ours.len() == theirs.len() {
        return;
    }
    let lo = at.saturating_sub(4);
    let win = |words: &[u32]| -> String {
        words[lo..words.len().min(at + 4)]
            .iter()
            .enumerate()
            .map(|(i, w)| format!("{}:{w:08x}", lo + i))
            .collect::<Vec<_>>()
            .join(" ")
    };
    panic!(
        "{role}: our Tensix stream differs from ttnn's at word {at} \
         (ours {} words, ttnn {} words)\n  ours: {}\n  ttnn: {}",
        ours.len(),
        theirs.len(),
        win(ours),
        win(theirs)
    );
}

/// The row's three compute binaries, instruction for instruction.
#[test]
fn our_row_tensix_stream_matches_ttnns() {
    let kernel = Kernel::parse(&row_program()).expect("the row program parses");
    let module = compile::compile(&kernel, Target::Blackhole).expect("the row program compiles");
    let ours = &module.blackhole().tensix_cores;
    if std::env::var("SKAM_WORDS").ok().as_deref() == Some("2") {
        for (role, r) in [("unpack", 0usize), ("math", 1), ("pack", 2)] {
            for (i, w) in ours[r].iter().enumerate() {
                eprintln!("WORD {role} {i} {w:08x}");
            }
        }
    }
    if std::env::var_os("SKAM_WORDS").is_some() {
        for (role, r, theirs) in [
            ("unpack", 0usize, UNPACK),
            ("math", 1, MATH),
            ("pack", 2, PACK),
        ] {
            let o = &ours[r];
            let t = fixture(theirs);
            eprintln!("{role}: ours {} words, ttnn {} words", o.len(), t.len());
            for i in 0..o.len().min(t.len()).min(60) {
                if o[i] != t[i] {
                    eprintln!("{role}: first divergence at word {i}");
                    for j in i.saturating_sub(4)..(i + 12).min(o.len()).min(t.len()) {
                        eprintln!("  {j:3}: ours {:08x}   ttnn {:08x}", o[j], t[j]);
                    }
                    break;
                }
            }
        }
    }
    assert_same_stream("unpack (trisc0)", &ours[0], &fixture(UNPACK));
    assert_same_stream("math (trisc1)", &ours[1], &fixture(MATH));
    assert_same_stream("pack (trisc2)", &ours[2], &fixture(PACK));
}
