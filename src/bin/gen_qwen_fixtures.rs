// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! Write the synthetic parameters and host `f64` references that drive
//! `tests/qwen_small_e2e.rs`, next to the tracked `programs/qwen_*.ir`
//! program text.
//!
//! The `.ir` programs are the source: this generator reads each
//! `programs/qwen_<name>.ir`, checks that the program's declared parameter
//! list (dtype and shape) matches the values it is about to write, and emits
//! `programs/qwen_<name>.fx`: the parameters in the program's own declaration
//! order, plus a host `f64` reference for every parameter the fixture checks.
//!
//! **Real value ranges, small shapes.**  The synthetic data is generated from
//! the real checkpoint's per-class statistics (recorded in
//! `programs/qwen_stats.txt`): Q4_0 pages use the real `blk.0.attn_qkv` nibble
//! and scale ranges, dense weights the dense `ssm_out`/`ffn_down` band, norm
//! weights the near-1 checkpoint vectors, and activations the post-norm
//! regime (bulk RMS 1, sparse tails to +-30, signed zeros, subnormal tinies,
//! and a bf16-max lane in the copy case).
//!
//! The `.fx` output is generated, never committed. Run from `skamandros`:
//!
//! ```text
//! cargo run --bin gen_qwen_fixtures -- [--out DIR] [--only CASE]
//! ```
//!
//! The default out directory is this crate's `programs/`.

use std::fs;
use std::path::{Path, PathBuf};

#[path = "gen_qwen_fixtures/refs.rs"]
mod refs;

use refs::{attn, bfp8, blocks, conv, embed, gdn_chunk, norm, ops, prefill, q4_0, ssm, step};

/// The same truncation `zyx`'s `bf16` uses (`to_bits() >> 16`): the fixtures
/// are byte-for-byte what the model-side generator emitted.
#[derive(Clone, Copy)]
pub struct Bf16(u16);

impl Bf16 {
    /// The largest finite bf16, as `zyx::bf16::MAX`.
    const MAX: Self = Self(0x7f7f);

    pub fn from_f32(x: f32) -> Self {
        Self((x.to_bits() >> 16) as u16)
    }

    pub fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }
}

impl From<Bf16> for f32 {
    fn from(b: Bf16) -> Self {
        f32::from_bits(u32::from(b.0) << 16)
    }
}

type Error = std::io::Error;

// ---------------------------------------------------------------------------
// Fixture container
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dt {
    F32,
    Bf16,
    I32,
    Bool,
    Bf8,
}

impl Dt {
    fn tag(self) -> u8 {
        match self {
            Dt::F32 => 0,
            Dt::Bf16 => 1,
            Dt::I32 => 2,
            Dt::Bool => 3,
            Dt::Bf8 => 4,
        }
    }

    fn elem(self) -> usize {
        match self {
            Dt::F32 | Dt::I32 => 4,
            Dt::Bf16 => 2,
            Dt::Bool | Dt::Bf8 => 1,
        }
    }
}

/// Swizzle a row-major flat page list into the skamandros page image:
/// each 32x32 page becomes four 16x16 faces, face `fr*2+fc`, each row-major.
/// `el` is the element width in bytes. Scalars and non-page arrays are
/// unchanged.
fn tile_pages(bytes: &mut [u8], el: usize) {
    let page = 1024 * el;
    if el == 0 || bytes.len() % page != 0 {
        return;
    }
    let pages = bytes.len() / page;
    let src = bytes.to_vec();
    for p in 0..pages {
        for r in 0..32 {
            for c in 0..32 {
                let face = (r / 16) * 2 + (c / 16);
                let within = (r % 16) * 16 + (c % 16);
                let si = p * page + (r * 32 + c) * el;
                let di = p * page + (face * 256 + within) * el;
                bytes[di..di + el].copy_from_slice(&src[si..si + el]);
            }
        }
    }
}

#[derive(Clone)]
struct Check {
    /// Relative-to-peak tolerance; `0.0` is bit-exact on the declared dtype.
    rel: f64,
    /// Lane indices the reference covers (a column or a row copy, not always
    /// the whole parameter).
    idx: Vec<u32>,
    want: Vec<f64>,
}

#[derive(Clone)]
struct Param {
    dt: Dt,
    bytes: Vec<u8>,
    check: Option<Check>,
}

impl Param {
    fn f32(v: &[f32]) -> Self {
        let mut bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        tile_pages(&mut bytes, 4);
        Self {
            dt: Dt::F32,
            bytes,
            check: None,
        }
    }

    fn bf16(v: &[f32]) -> Self {
        let mut bytes: Vec<u8> = v
            .iter()
            .flat_map(|&x| Bf16::from_f32(x).to_le_bytes())
            .collect();
        tile_pages(&mut bytes, 2);
        Self {
            dt: Dt::Bf16,
            bytes,
            check: None,
        }
    }

    fn bf16_bits(v: &[Bf16]) -> Self {
        let mut bytes: Vec<u8> = v.iter().flat_map(|b| b.to_le_bytes()).collect();
        tile_pages(&mut bytes, 2);
        Self {
            dt: Dt::Bf16,
            bytes,
            check: None,
        }
    }

    fn f32_f64(v: &[f64]) -> Self {
        let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        Self::f32(&v)
    }

    fn i32(v: &[i32]) -> Self {
        let mut bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        tile_pages(&mut bytes, 4);
        Self {
            dt: Dt::I32,
            bytes,
            check: None,
        }
    }

    fn bf8_page_words(v: &[i32]) -> Self {
        Self {
            dt: Dt::Bf8,
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            check: None,
        }
    }

    fn zero(dt: Dt, count: usize) -> Self {
        Self {
            dt,
            bytes: vec![0u8; count * dt.elem()],
            check: None,
        }
    }

    /// Mark this parameter checked against `want` at `rel * peak`.
    fn checked(self, want: Vec<f64>, rel: f64) -> Self {
        let idx = (0..want.len() as u32).collect();
        self.checked_idx(idx, want, rel)
    }

    fn checked_idx(mut self, idx: Vec<u32>, want: Vec<f64>, rel: f64) -> Self {
        assert_eq!(idx.len(), want.len());
        self.check = Some(Check { rel, idx, want });
        self
    }

    /// Mark every lane checked against its own datum (a constant page).
    fn checked_f32(self, want: Vec<f32>, rel: f64) -> Self {
        self.checked(want.into_iter().map(f64::from).collect(), rel)
    }
}

#[derive(Clone, Copy)]
struct TextParam {
    dt: Dt,
    count: usize,
}

/// The program-text parameter declarations, in head order.
fn text_params(text: &str) -> Vec<TextParam> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix('%') else {
            continue;
        };
        let Some((_, rest)) = rest.split_once(" = param") else {
            continue;
        };
        let rest = rest.strip_prefix("_mut").unwrap_or(rest);
        let mut words = rest.split_whitespace();
        let dt = match words.next().expect("a param dtype") {
            "f32" => Dt::F32,
            "bf16" => Dt::Bf16,
            "i32" => Dt::I32,
            "bool" => Dt::Bool,
            "bf8" | "bfp8" => Dt::Bf8,
            other => panic!("text_params: unknown dtype {other}"),
        };
        let shape = words.next().expect("a param shape");
        let count: usize = shape
            .split(',')
            .map(|d| d.parse::<usize>().expect("a param dim"))
            .product();
        // `param <dt> 0` is a scalar `Variable`: one 32-bit word.
        out.push(TextParam {
            dt,
            count: if count == 0 { 1 } else { count },
        });
    }
    out
}

fn write_fixture(
    out: &Path, 
    name: &str, 
    params: &[Param]) -> Result<(), Error> {
    let text = fs::read_to_string(out.join(format!("qwen_{name}.ir")))?;
    let declared = text_params(&text);
    assert_eq!(
        declared.len(),
        params.len(),
        "{name}: program declares {} params, fixture supplies {}",
        declared.len(),
        params.len()
    );
    for (i, (d, p)) in declared.iter().zip(params).enumerate() {
        assert_eq!(d.dt, p.dt, "{name}: param {i} dtype");
        let expect = if d.dt == Dt::Bf8 {
            // A `bf8` param counts datums; its tile page is 1088 bytes.
            (d.count.div_ceil(1024)) * 1088
        } else {
            d.count * d.dt.elem()
        };
        assert_eq!(
            expect,
            p.bytes.len(),
            "{name}: param {i} is {} bytes, program declares {} datums",
            p.bytes.len(),
            d.count
        );
        if let Some(c) = &p.check {
            assert!(c.idx.iter().all(|&j| (j as usize) < d.count));
        }
    }

    let mut blob = Vec::new();
    blob.extend_from_slice(b"QFX1");
    blob.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for p in params {
        blob.push(if p.check.is_some() { 1 } else { 0 });
        blob.push(p.dt.tag());
        blob.extend_from_slice(&(p.bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&p.bytes);
        if let Some(c) = &p.check {
            blob.extend_from_slice(&c.rel.to_le_bytes());
            blob.extend_from_slice(&(c.want.len() as u64).to_le_bytes());
            for i in &c.idx {
                blob.extend_from_slice(&i.to_le_bytes());
            }
            for v in &c.want {
                blob.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    fs::write(out.join(format!("qwen_{name}.fx")), blob)?;
    eprintln!("{name}: {} params, {} bytes of .ir", params.len(), text.len());
    Ok(())
}

// ---------------------------------------------------------------------------
// Real-range synthetic data
//
// Per-class statistics measured from the checkpoint (see `qwen_stats.txt`):
//   Q4_0 blk.0.attn_qkv  dequant weights [-0.3359, 0.4512], σ 0.0154;
//                        scales [-0.0564, 0.0420], σ 0.00469.
//   dense bf16 ssm_out   [-1.289, 1.227], σ 0.0154; ffn_down σ 0.0104.
//   attn_norm.weight     0.870 .. 1.194 (mean 0.973, σ 0.043).
//   ssm_norm.weight      0.764 .. 0.938.
//   ssm_a                -0.335 .. -0.004.
//   ssm_dt.bias          -5.72 .. 19.25.
//   ssm_conv1d.weight    -0.535 .. 0.434, σ 0.0349.
// Post-norm activations: bulk RMS ~1, sparse tails to ±30 (block-0 peak 9.4).
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.u32()) / f64::from(u32::MAX)
    }

    fn signed01(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }

    /// A sum of uniforms, close enough to normal for a synthetic fixture.
    fn normal(&mut self) -> f64 {
        (0..6).map(|_| self.signed01()).sum::<f64>() / 1.4
    }
}

/// Post-norm activation: bulk RMS 1 with sparse tails, signed zeros and
/// subnormal tinies.  `peak` sets the tail amplitude.
fn activation(n: usize, seed: u64, peak: f64) -> Vec<f32> {
    let mut r = Lcg::new(seed);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let x = match i % 97 {
            0 => -0.0,
            1 => f32::from_bits(1).into(), // 1.4e-45 subnormal
            2 => 1e-39,                    // subnormal
            3 => peak,
            4 => -peak,
            5 => peak * 0.25,
            _ => r.normal(),
        };
        v.push(x as f32);
    }
    v
}

fn weight(n: usize, seed: u64, sigma: f64) -> Vec<f32> {
    let mut r = Lcg::new(seed);
    (0..n)
        .map(|i| {
            let x = match i % 211 {
                0 => 0.0,
                1 => f32::from_bits(1).into(),
                _ => (r.normal() * sigma).clamp(-1.3, 1.3),
            };
            x as f32
        })
        .collect()
}

fn norm_weight(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Lcg::new(seed);
    (0..n)
        .map(|_| (0.973 + r.normal() * 0.043).clamp(0.72, 1.20) as f32)
        .collect()
}

fn q4_pages(rows: usize, cols: usize, seed: u64, real: bool) -> (Vec<u8>, Vec<f32>) {
    let mut r = Lcg::new(seed);
    let blocks = cols / 32;
    let mut nibbles = vec![0u8; rows * cols];
    let mut scales = vec![0f32; blocks * rows];
    for n in 0..rows {
        for kb in 0..blocks {
            let base = n * cols + kb * 32;
            for j in 0..32 {
                nibbles[base + j] = (r.u32() & 0xF) as u8;
            }
            // Real `blk.0.attn_qkv` scale band, with signed zeros.
            scales[kb * rows + n] = if (n + kb) % 257 == 0 {
                0.0
            } else if real {
                (-0.0564 + r.unit() * 0.0984) as f32
            } else {
                0.0625 * (1 + ((n / 32) % 3)) as f32
            };
        }
    }
    (nibbles, scales)
}

/// `A` page grid (`k_blocks` pages) from a row-major `[32][k]` matrix.
fn a_pages_from(a: &[f32], k_blocks: usize) -> Vec<f32> {
    let k = k_blocks * 32;
    assert_eq!(a.len(), 32 * k);
    let mut grid = vec![0f32; k_blocks * 1024];
    for kb in 0..k_blocks {
        for i in 0..32 {
            for c in 0..32 {
                grid[kb * 1024 + i * 32 + c] = a[i * k + kb * 32 + c];
            }
        }
    }
    grid
}

fn a_pages_bf16_bits(a: &[f32], k_blocks: usize) -> (Vec<Bf16>, Vec<f32>) {
    let grid = a_pages_from(a, k_blocks);
    let bits: Vec<Bf16> = grid.iter().map(|&x| Bf16::from_f32(x)).collect();
    let exact = bits.iter().map(|&b| f32::from(b)).collect();
    (bits, exact)
}

fn unpack_a(grid: &[f32], k_blocks: usize) -> Vec<f32> {
    let k = k_blocks * 32;
    let mut out = vec![0f32; 32 * k];
    for kb in 0..k_blocks {
        for i in 0..32 {
            for c in 0..32 {
                out[i * k + kb * 32 + c] = grid[kb * 1024 + i * 32 + c];
            }
        }
    }
    out
}

fn answer_pages(want: &[f64], tiles: usize) -> Vec<f64> {
    let rows = tiles * 32;
    let mut pages = vec![0f64; tiles * 1024];
    for t in 0..tiles {
        for i in 0..32 {
            for j in 0..32 {
                pages[t * 1024 + i * 32 + j] = want[i * rows + t * 32 + j];
            }
        }
    }
    pages
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut wt = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            wt[c * rows + r] = w[r * cols + c];
        }
    }
    wt
}

fn matmul_f64(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for p in 0..k {
                s += f64::from(a[i * k + p]) * f64::from(b[p * n + j]);
            }
            out[i * n + j] = s;
        }
    }
    out
}

fn dense_b_pages(w: &[f32], rows: usize, cols: usize) -> Vec<Bf16> {
    let k_blocks = cols / 32;
    let tiles = rows / 32;
    let mut pages = vec![Bf16::from_f32(0.0); k_blocks * tiles * 1024];
    for k in 0..k_blocks {
        for t in 0..tiles {
            let base = (k * tiles + t) * 1024;
            for c in 0..32 {
                for j in 0..32 {
                    pages[base + c * 32 + j] = Bf16::from_f32(w[(t * 32 + j) * cols + k * 32 + c]);
                }
            }
        }
    }
    pages
}

fn page_grid(v: &[f32]) -> Vec<f32> {
    assert_eq!(v.len() % 32, 0);
    let pages = v.len() / 32;
    let mut grid = vec![0f32; pages * 1024];
    for p in 0..pages {
        grid[p * 1024..p * 1024 + 32].copy_from_slice(&v[p * 32..p * 32 + 32]);
    }
    grid
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

/// Fields one `gemm4`-family launch writes out of a page group: [`Q4_LEGS`]
/// of the `BLOCKS_PER_PAGE` fields, starting at `field_base`. A `Q4_0` weight
/// projection is *two* launches of the same builder (`field_base` 0 and 4)
/// writing one answer buffer at page `g*8 + field`, so a fixture that checked
/// every page of one launch would demand the other half's answer.
const Q4_LEGS: usize = 4;

/// The lanes of `pages` (`tokens * tiles` f32 pages) a launch covers.
///
/// Page `m*tiles + t` is the `m`th token's output tile `t`; the launch writes it
/// only when tile `t`'s field (`t % BLOCKS_PER_PAGE`) is inside its leg window.
fn leg_check(
    pages: &[f64],
    tiles: usize,
    tokens: usize,
    field_base: usize,
    legs: usize,
) -> (Vec<u32>, Vec<f64>) {
    assert_eq!(pages.len(), tokens * tiles * 1024);
    assert!(
        field_base + legs <= q4_0::BLOCKS_PER_PAGE,
        "field {field_base} with {legs} legs is outside a page's {} fields",
        q4_0::BLOCKS_PER_PAGE
    );
    let mut idx = Vec::new();
    let mut want = Vec::new();
    for m in 0..tokens {
        for t in 0..tiles {
            let field = t % q4_0::BLOCKS_PER_PAGE;
            if field < field_base || field >= field_base + legs {
                continue;
            }
            let page = (m * tiles + t) * 1024;
            for lane in 0..1024 {
                idx.push((page + lane) as u32);
                want.push(pages[page + lane]);
            }
        }
    }
    (idx, want)
}

fn q4_case(out: &Path, residual: bool, a_bf16_in: bool, field_base: usize) -> Result<(), Error> {
    const K_BLOCKS: usize = 2;
    const TILES: usize = 8;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let (nibbles, scales) = q4_pages(rows, cols, 0x04, true);
    let (packed, sc) = q4_0::pack(&nibbles, &scales, rows, cols);
    let w: Vec<f32> = q4_0::reference(&nibbles, &scales, rows, cols)
        .iter()
        .map(|&v| f32::from(Bf16::from_f32(v)))
        .collect();
    let wt = transpose(&w, rows, cols);

    let a = activation(32 * cols, 11, 9.4);
    let mut a_mat = a.clone();
    if !a_bf16_in {
        a_mat = a_mat
            .iter()
            .map(|&v| f32::from(Bf16::from_f32(v)))
            .collect();
    }
    let mut want = matmul_f64(&a_mat, &wt, 32, cols, rows);

    let mut params = Vec::new();
    if a_bf16_in {
        let (bits, _) = a_pages_bf16_bits(&a, K_BLOCKS);
        params.push(Param::bf16_bits(&bits));
    } else {
        params.push(Param::f32(&a_pages_from(&a, K_BLOCKS)));
    }
    params.push(Param::i32(&packed));
    params.push(Param::f32(&sc));
    if residual {
        let skip = page_grid(&activation(rows, 12, 8.0));
        params.push(Param::f32(&skip));
        // The residual add reads the skip page grid, one page per tile.
        for i in 0..32 {
            for j in 0..rows {
                want[i * rows + j] += f64::from(skip[j / 32 * 1024 + i * 32 + j % 32]);
            }
        }
    }
    // Only this launch's four fields are written; the other four pages of the
    // group belong to the sibling `field_base + 4` launch.
    let pages = answer_pages(&want, TILES);
    let (idx, leg_want) = leg_check(&pages, TILES, 1, field_base, Q4_LEGS);
    let suffix = if field_base == 0 {
        String::new()
    } else {
        format!("_f{field_base}")
    };
    if residual {
        let ans_at = params.len();
        params.push(Param::f32(&vec![0f32; TILES * 1024]));
        params[ans_at] = params[ans_at].clone().checked_idx(idx, leg_want, 1e-2);
        params.push(Param::zero(Dt::F32, 1024));
        write_fixture(
            out, 
            &format!("q4_gemm4_fused_residual{suffix}"), 
            &params)?;
        return Ok(());
    }
    let answer = params.len();
    params.push(Param::f32(&vec![0f32; TILES * 1024]));
    params[answer] = params[answer].clone().checked_idx(idx, leg_want, 1e-2);
    if a_bf16_in {
        params.push(Param::zero(Dt::Bf16, 1024));
        write_fixture(
            out, 
            &format!("q4_gemm4_fused_bf16{suffix}"), 
            &params)?;
    } else {
        params.push(Param::zero(Dt::F32, 1024));
        write_fixture(
            out, 
            &format!("q4_gemm4_fused{suffix}"), 
            &params)?;
    }
    Ok(())
}

fn q4_prefill_case(out: &Path, field_base: usize) -> Result<(), Error> {
    const K_BLOCKS: usize = 2;
    const TILES: usize = 8;
    const TOKENS: usize = 4;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let (nibbles, scales) = q4_pages(rows, cols, 0x14, true);
    let (packed, sc) = q4_0::pack(&nibbles, &scales, rows, cols);
    let w: Vec<f32> = q4_0::reference(&nibbles, &scales, rows, cols)
        .iter()
        .map(|&v| f32::from(Bf16::from_f32(v)))
        .collect();
    let wt = transpose(&w, rows, cols);

    let a = activation(TOKENS * 32 * cols, 21, 9.4);
    let (bits, exact) = a_pages_bf16_bits(&a, TOKENS * K_BLOCKS);
    let mut want = vec![0f64; TOKENS * 32 * rows];
    for m in 0..TOKENS {
        let a_grid = &exact[m * K_BLOCKS * 1024..(m + 1) * K_BLOCKS * 1024];
        let a_mat = unpack_a(a_grid, K_BLOCKS);
        let o = matmul_f64(&a_mat, &wt, 32, cols, rows);
        for i in 0..32 {
            for j in 0..rows {
                want[m * 32 * rows + i * rows + j] = o[i * rows + j];
            }
        }
    }
    let mut want_pages = vec![0f64; TOKENS * TILES * 1024];
    for m in 0..TOKENS {
        for t in 0..TILES {
            for i in 0..32 {
                for j in 0..32 {
                    want_pages[(m * TILES + t) * 1024 + i * 32 + j] =
                        want[m * 32 * rows + i * rows + t * 32 + j];
                }
            }
        }
    }
    let suffix = if field_base == 0 {
        String::new()
    } else {
        format!("_f{field_base}")
    };
    let mut params = vec![
        Param {
            dt: Dt::Bf16,
            bytes: {
                let mut b: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
                tile_pages(&mut b, 2);
                b
            },
            check: None,
        },
        Param::i32(&packed),
        Param::f32(&sc),
        Param::f32(&vec![0f32; TOKENS * TILES * 1024]),
    ];
    let ans = params.len() - 1;
    // A prefill launch is one field (`legs = 1`) of every page group: page
    // `m*tiles + field_base` per token.
    let (idx, leg_want) = leg_check(&want_pages, TILES, TOKENS, field_base, 1);
    params[ans] = params[ans].clone().checked_idx(idx, leg_want, 1e-2);
    write_fixture(
        out, 
        &format!("q4_gemm4_prefill{suffix}"), 
        &params)?;

    let fields = 8usize;
    let mut params = Vec::new();
    let mut want = vec![0f64; TOKENS * TILES * 1024];
    for f in 0..fields {
        let v = activation(TOKENS * TILES * 1024, 0x40 + f as u64, 9.4);
        for m in 0..TOKENS {
            for t in (0..TILES).filter(|t| t % fields == f) {
                for i in 0..32 {
                    for j in 0..32 {
                        want[(m * TILES + t) * 1024 + i * 32 + j] =
                            f64::from(v[(m * TILES + t) * 1024 + i * 32 + j]);
                    }
                }
            }
        }
        params.push(Param::f32(&v));
    }
    let ans = params.len();
    params.push(Param::f32(&vec![0f32; TOKENS * TILES * 1024]));
    params[ans] = params[ans].clone().checked(want, 0.0);
    write_fixture(
        out, 
        "q4_gemm4_prefill_merge", 
        &params)?;
    Ok(())
}

const STATS: &str = "\
Qwen fixture value ranges, derived from the real checkpoint files once
(examples/models/Qwen3.5-27B-Q4_0.gguf, Qwen3.5-27B-Q4_0.pages.gguf,
Qwen3.5-27B-bfp8T.pages.gguf; measured with gguf + numpy, 2026-11-26).

Q4_0 blk.0.attn_qkv.weight (raw Q4_0 blocks, 5120x10240):
  dequantised weights  min -0.3359  max 0.4512  mean ~0  sigma 0.0154
  scales               min -0.0564  max 0.0420  mean ~0  sigma 0.00469
Q4_0 blk.0.ffn_gate.weight: weights min -0.2540 max 0.4102 sigma 0.00987
Dense bf16 blk.0.ssm_out.weight:  min -1.289 max 1.227 sigma 0.0154
Dense bf16 blk.0.ffn_down.weight: min -0.961 max 0.836 sigma 0.0104
blk.0.attn_norm.weight: 0.870 .. 1.194 (mean 0.973, sigma 0.043)
blk.0.ssm_norm.weight:  0.764 .. 0.938
blk.0.ssm_a:           -0.335 .. -0.004
blk.0.ssm_dt.bias:     -5.72 .. 19.25
blk.0.ssm_conv1d.weight: -0.535 .. 0.434 sigma 0.0349
Post-norm activations: bulk RMS ~1, sparse tails to +-30 (step block-0 peak
9.4). Fixtures add signed zeros, f32 subnormals (1.4e-45, 1e-39) and a
bf16-max lane in cast_to_bf16.

Generator: examples/qwen3.8-27b-tenstorrent/src/bin/gen_qwen_fixtures.rs
Fixtures: qwen_<builder>.ir (program text) + qwen_<builder>.fx (parameters,
dtypes/counts, host f64 reference and tolerance).
";

fn main() -> Result<(), Error> {
    let mut out = Path::new(env!("CARGO_MANIFEST_DIR")).join("programs");
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--out") {
        out = PathBuf::from(args.get(i + 1).expect("--out DIR"));
    }
    fs::create_dir_all(&out)?;
    fs::write(out.join("qwen_stats.txt"), STATS)?;
    let only = args
        .iter()
        .position(|a| a == "--only")
        .map(|i| args[i + 1].clone());
    if let Some(only) = &only {
        match only.as_str() {
            "l2" => {
                l2_case(&out)?;
                return Ok(());
            }
            "step" => {
                step_case(&out)?;
                return Ok(());
            }
            "pack_rows" => {
                pack_rows_case(&out)?;
                return Ok(());
            }
            "embed" => {
                embed_case(&out)?;
                return Ok(());
            }
            "ops" => {
                ops_case(&out)?;
                return Ok(());
            }
            "prefill" => {
                prefill_case(&out)?;
                return Ok(());
            }
            "ssm" => {
                ssm_case(&out, false)?;
                ssm_case(&out, true)?;
                return Ok(());
            }
            "gdn_fused" => {
                gdn_fused_case(&out, None)?;
                return Ok(());
            }
            "gdn_fused_s3" => {
                gdn_fused_case(&out, Some(3))?;
                return Ok(());
            }
            "gdn_fused_y3d" => {
                gdn_fused_case(&out, Some(7))?;
                return Ok(());
            }
            "q4" => {
                for field_base in [0usize, Q4_LEGS] {
                    q4_case(&out, false, false, field_base)?;
                    q4_case(&out, false, true, field_base)?;
                    q4_case(&out, true, false, field_base)?;
                }
                for field in 0..q4_0::BLOCKS_PER_PAGE {
                    q4_prefill_case(&out, field)?;
                }
                return Ok(());
            }
            other => panic!("--only {other}: unknown case"),
        }
    }
    for field_base in [0usize, Q4_LEGS] {
        q4_case(&out, false, false, field_base)?;
        q4_case(&out, false, true, field_base)?;
        q4_case(&out, true, false, field_base)?;
    }
    // The production prefill launches one field per call (`fields = 8`), so
    // every field is its own fixture.
    for field in 0..q4_0::BLOCKS_PER_PAGE {
        q4_prefill_case(&out, field)?;
    }
    bfp8_case(&out, false)?;
    bfp8_case(&out, true)?;
    bfp8_prefill_case(&out)?;
    dense_case(&out, 1, false)?;
    dense_case(&out, 2, false)?;
    dense_case(&out, 1, true)?;
    dense_prefill_case(&out)?;
    norm_case(&out)?;
    ops_case(&out)?;
    conv_case(&out)?;
    l2_case(&out)?;
    ssm_case(&out, false)?;
    ssm_case(&out, true)?;
    delta_case(&out)?;
    gdn_fused_case(&out, None)?;
    gdn_fused_case(&out, Some(3))?;
    gdn_fused_case(&out, Some(7))?;
    attn_case(&out)?;
    embed_case(&out)?;
    gdn_case(&out)?;
    prefill_case(&out)?;
    step_case(&out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Bfp8 family
// ---------------------------------------------------------------------------

fn bfp8_case(out: &Path, residual: bool) -> Result<(), Error> {
    const K_BLOCKS: usize = 2;
    const TILES: usize = 2;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let w = weight(rows * cols, 0x81, 0.0154);
    let words = bfp8::pack_pages(&w, rows, cols);
    let w_dec = bfp8::decode_pages(&words, rows, cols);
    let wt = transpose(&w_dec, rows, cols);
    let a = activation(32 * cols, 0x82, 9.4);
    let (bits, exact) = a_pages_bf16_bits(&a, K_BLOCKS);
    let mut want = matmul_f64(&unpack_a(&exact, K_BLOCKS), &wt, 32, cols, rows);
    let mut params = vec![
        Param {
            dt: Dt::Bf16,
            bytes: {
                let mut b: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
                tile_pages(&mut b, 2);
                b
            },
            check: None,
        },
        Param::bf8_page_words(&words),
        Param::f32(&vec![0f32; TILES * 1024]),
    ];
    let ans = 2usize;
    if residual {
        let skip = page_grid(&activation(rows, 0x83, 8.0));
        params.insert(3, Param::f32(&skip));
        for i in 0..32 {
            for j in 0..rows {
                want[i * rows + j] += f64::from(skip[j / 32 * 1024 + i * 32 + j % 32]);
            }
        }
    }
    params.push(Param::zero(Dt::Bf16, 1024));
    params[ans] = params[ans]
        .clone()
        .checked(answer_pages(&want, TILES), 1e-2);
    write_fixture(
        out, 
        if residual {
            "bfp8_gemm_fused_residual"
        } else {
            "bfp8_gemm_fused"
        }, 
        &params)
}

fn bfp8_prefill_case(out: &Path) -> Result<(), Error> {
    const K_BLOCKS: usize = 2;
    const TILES: usize = 16;
    const TOKENS: usize = 32;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let w = weight(rows * cols, 0x84, 0.0154);
    let words = bfp8::pack_pages(&w, rows, cols);
    let w_dec = bfp8::decode_pages(&words, rows, cols);
    let wt = transpose(&w_dec, rows, cols);
    let a = activation(TOKENS * 32 * cols, 0x85, 9.4);
    let (bits, exact) = a_pages_bf16_bits(&a, TOKENS * K_BLOCKS);
    let mut want = vec![0f64; TOKENS * TILES * 1024];
    for m in 0..TOKENS {
        let grid = &exact[m * K_BLOCKS * 1024..(m + 1) * K_BLOCKS * 1024];
        let o = matmul_f64(&unpack_a(grid, K_BLOCKS), &wt, 32, cols, rows);
        for t in 0..TILES {
            for i in 0..32 {
                for j in 0..32 {
                    want[(m * TILES + t) * 1024 + i * 32 + j] = o[i * rows + t * 32 + j];
                }
            }
        }
    }
    let params = vec![
        Param {
            dt: Dt::Bf16,
            bytes: {
                let mut b: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
                tile_pages(&mut b, 2);
                b
            },
            check: None,
        },
        Param::bf8_page_words(&words),
        Param::bf16(&vec![0f32; TOKENS * TILES * 1024]).checked(want, 1e-2),
    ];
    write_fixture(
        out, 
        "bfp8_prefill_mcast", 
        &params)
}

// ---------------------------------------------------------------------------
// Dense family
// ---------------------------------------------------------------------------

fn dense_case(out: &Path, fields: usize, residual: bool) -> Result<(), Error> {
    const K_BLOCKS: usize = 4;
    const TILES: usize = 2;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let a = activation(32 * cols, 0x90, 9.4);
    let (a_bits, a_exact) = a_pages_bf16_bits(&a, K_BLOCKS);
    let a_mat = unpack_a(&a_exact, K_BLOCKS);
    let mut params = vec![Param::bf16_bits(&a_bits)];
    let mut wants = Vec::new();
    for f in 0..fields {
        let w = weight(rows * cols, 0x91 + f as u64, 0.015);
        let pages = dense_b_pages(&w, rows, cols);
        let w_exact: Vec<f32> = w.iter().map(|&v| f32::from(Bf16::from_f32(v))).collect();
        let wt = transpose(&w_exact, rows, cols);
        wants.push(matmul_f64(&a_mat, &wt, 32, cols, rows));
        params.push(Param {
            dt: Dt::Bf16,
            bytes: {
                let mut b: Vec<u8> = pages.iter().flat_map(|x| x.to_le_bytes()).collect();
                tile_pages(&mut b, 2);
                b
            },
            check: None,
        });
    }
    if residual {
        let skip = page_grid(&activation(rows, 0x93, 8.0));
        params.push(Param::f32(&skip));
        for i in 0..32 {
            for j in 0..rows {
                wants[0][i * rows + j] += f64::from(skip[j / 32 * 1024 + i * 32 + j % 32]);
            }
        }
        params.push(
            Param::f32(&vec![0f32; TILES * 1024]).checked(answer_pages(&wants[0], TILES), 1e-2),
        );
        return write_fixture(
            out, 
            "dense_band_residual", 
            &params);
    }
    for want in &wants {
        params.push(Param::f32(&vec![0f32; TILES * 1024]).checked(answer_pages(want, TILES), 1e-2));
    }
    let name = if fields == 1 {
        "dense_matmul_band"
    } else {
        "dense_matmul_band_fields"
    };
    write_fixture(out,  name,  &params)
}

fn dense_prefill_case(out: &Path) -> Result<(), Error> {
    const K_BLOCKS: usize = 2;
    const TILES: usize = 2;
    const TOKENS: usize = 2;
    let rows = TILES * 32;
    let cols = K_BLOCKS * 32;
    let a = activation(TOKENS * 32 * cols, 0x94, 9.4);
    let (a_bits, a_exact) = a_pages_bf16_bits(&a, TOKENS * K_BLOCKS);
    let w = weight(rows * cols, 0x95, 0.015);
    let b_pages = dense_b_pages(&w, rows, cols);
    let w_exact: Vec<f32> = w.iter().map(|&v| f32::from(Bf16::from_f32(v))).collect();
    let wt = transpose(&w_exact, rows, cols);
    let mut want = vec![0f64; TOKENS * TILES * 1024];
    for m in 0..TOKENS {
        let grid = &a_exact[m * K_BLOCKS * 1024..(m + 1) * K_BLOCKS * 1024];
        let o = matmul_f64(&unpack_a(grid, K_BLOCKS), &wt, 32, cols, rows);
        for t in 0..TILES {
            for i in 0..32 {
                for j in 0..32 {
                    want[(m * TILES + t) * 1024 + i * 32 + j] = o[i * rows + t * 32 + j];
                }
            }
        }
    }
    let params = vec![
        Param {
            dt: Dt::Bf16,
            bytes: {
                let mut b: Vec<u8> = a_bits.iter().flat_map(|x| x.to_le_bytes()).collect();
                tile_pages(&mut b, 2);
                b
            },
            check: None,
        },
        Param::bf16_bits(&b_pages),
        Param::f32(&vec![0f32; TOKENS * TILES * 1024]).checked(want, 1e-2),
    ];
    write_fixture(
        out, 
        "dense_prefill", 
        &params)
}

// ---------------------------------------------------------------------------
// Norm family
// ---------------------------------------------------------------------------

fn norm_reference(x: &[f32], w: &[f32], tiles: usize, eps: f32) -> Vec<f32> {
    let hidden = tiles * 32;
    let mut out = x.to_vec();
    for row in 0..32 {
        let mut sum = 0f64;
        for t in 0..tiles {
            for j in 0..32 {
                let v = f64::from(x[t * 1024 + row * 32 + j]);
                sum += v * v;
            }
        }
        let rms = (sum / hidden as f64 + f64::from(eps)).sqrt().recip();
        for t in 0..tiles {
            for j in 0..32 {
                out[t * 1024 + row * 32 + j] =
                    (f64::from(x[t * 1024 + row * 32 + j]) * rms * f64::from(w[t * 32 + j])) as f32;
            }
        }
    }
    out
}

fn norm_factor_reference(x: &[f32], tiles: usize, eps: f32) -> Vec<f32> {
    let hidden = tiles * 32;
    let mut page = vec![0f32; 1024];
    for row in 0..32 {
        let mut sum = 0f64;
        for t in 0..tiles {
            for j in 0..32 {
                let v = f64::from(x[t * 1024 + row * 32 + j]);
                sum += v * v;
            }
        }
        let rms = (sum / hidden as f64 + f64::from(eps)).sqrt().recip() as f32;
        page[row * 32..(row + 1) * 32].fill(rms);
    }
    page
}

fn norm_case(out: &Path) -> Result<(), Error> {
    const TILES: usize = 2;
    const EPS: f32 = 1e-6;
    let x = activation(TILES * 1024, 0xa0, 9.4);
    let w = norm_weight(TILES * 32, 0xa1);
    let factor = norm_factor_reference(&x, TILES, EPS);
    let f_params = vec![
        Param::f32(&x),
        Param::f32(&vec![0f32; 1024]).checked_idx(
            (0..32).map(|row| (row * 32) as u32).collect(),
            (0..32).map(|row| f64::from(factor[row * 32])).collect(),
            1e-3,
        ),
    ];
    write_fixture(
        out, 
        "norm_rms_norm_factors", 
        &f_params)?;
    let wp = norm::weight_pages(&w);
    let s_params = vec![
        Param::f32(&x),
        Param::f32(&factor),
        Param::f32(&wp),
        Param::f32(&vec![0f32; TILES * 1024])
            .checked(f64s(&norm_reference(&x, &w, TILES, EPS)), 1e-2),
    ];
    write_fixture(
        out, 
        "norm_rms_norm_scale", 
        &s_params)?;

    const TOKENS: usize = 2;
    let xr = activation(TOKENS * TILES * 1024, 0xa2, 9.4);
    let mut factor_rows = vec![0f32; TOKENS * 1024];
    for m in 0..TOKENS {
        let f = norm_factor_reference(&xr[m * TILES * 1024..(m + 1) * TILES * 1024], TILES, EPS);
        factor_rows[m * 1024..(m + 1) * 1024].copy_from_slice(&f);
    }
    let mut f_idx = Vec::new();
    let mut f_want = Vec::new();
    for m in 0..TOKENS {
        for row in 0..32 {
            f_idx.push((m * 1024 + row * 32) as u32);
            f_want.push(f64::from(factor_rows[m * 1024 + row * 32]));
        }
    }
    let fr_params = vec![
        Param::f32(&xr),
        Param::f32(&vec![0f32; TOKENS * 1024]).checked_idx(f_idx, f_want, 1e-3),
    ];
    write_fixture(
        out, 
        "norm_rms_norm_factors_rows", 
        &fr_params)?;
    let mut want = Vec::new();
    for m in 0..TOKENS {
        want.extend(norm_reference(
            &xr[m * TILES * 1024..(m + 1) * TILES * 1024],
            &w,
            TILES,
            EPS,
        ));
    }
    let sr_params = vec![
        Param::f32(&xr),
        Param::f32(&factor_rows),
        Param::f32(&wp),
        Param::f32(&vec![0f32; TOKENS * TILES * 1024]).checked(f64s(&want), 1e-2),
    ];
    write_fixture(
        out, 
        "norm_rms_norm_scale_rows", 
        &sr_params)
}

// ---------------------------------------------------------------------------
// Elementwise family
// ---------------------------------------------------------------------------

fn expand_row0_f64(want: &[f64]) -> Vec<f64> {
    let pages = want.len() / 32;
    let mut out = vec![0f64; pages * 1024];
    for p in 0..pages {
        for j in 0..32 {
            out[p * 1024 + j] = want[p * 32 + j];
        }
    }
    out
}

fn expand_row0(want: &[f32]) -> Vec<f64> {
    let pages = want.len() / 32;
    let mut out = vec![0f64; pages * 1024];
    for p in 0..pages {
        for j in 0..32 {
            out[p * 1024 + j] = f64::from(want[p * 32 + j]);
        }
    }
    out
}

fn ops_case(out: &Path) -> Result<(), Error> {
    const PAGES: usize = 2;
    let gate_v = activation(PAGES * 32, 0xb0, 9.4);
    let up_v = activation(PAGES * 32, 0xb1, 9.4);
    let gate = page_grid(&gate_v);
    let up = page_grid(&up_v);
    let want = ops::silu_gate_reference(&gate_v, &up_v);
    let params = vec![
        Param::f32(&gate),
        Param::f32(&up),
        Param::f32(&vec![0f32; PAGES * 1024]).checked(expand_row0(&want), 1e-3),
    ];
    write_fixture(out,  "ops_silu_gate",  &params)?;

    let mut params = vec![
        Param::f32(&gate),
        Param::f32(&up),
        Param::f32(&vec![0f32; PAGES * 1024]).checked(expand_row0(&want), 1e-3),
        Param::bf16(&vec![0f32; PAGES * 1024]),
    ];
    let bf_want: Vec<f64> = expand_row0(&want)
        .iter()
        .map(|&v| f64::from(f32::from(Bf16::from_f32(v as f32))))
        .collect();
    params[3] = params[3].clone().checked(bf_want, 0.0);
    write_fixture(
        out, 
        "ops_silu_gate_bf16", 
        &params)?;

    let a = activation(PAGES * 1024, 0xb2, 9.4);
    let b = activation(PAGES * 1024, 0xb3, 9.4);
    let want: Vec<f64> = a.iter().zip(&b).map(|(&x, &y)| f64::from(x + y)).collect();
    let params = vec![
        Param::f32(&a),
        Param::f32(&b),
        Param::f32(&vec![0f32; PAGES * 1024]).checked(want, 1e-6),
    ];
    write_fixture(out,  "ops_residual",  &params)?;

    let mut x = activation(PAGES * 1024, 0xb4, 9.4);
    // The bf16-max lane and the subnormal tinies are already covered by
    // `activation`; pin the exact maximum as well.
    x[6] = f32::from(Bf16::MAX);
    x[7] = -f32::from(Bf16::MAX);
    // The device's f32 path flushes a subnormal input (FTZ), so the
    // representable answer for such a lane is zero; `bf16` has f32's exponent
    // range, so the same rule covers a bf16-subnormal result. The fixture states
    // that answer exactly instead of demanding `bf16(subnormal)`
    // (`step_bcast_fields` states the same rule for its subnormal operands).
    let want: Vec<f64> = x
        .iter()
        .map(|&v| {
            if v != 0.0 && v.abs() < f32::MIN_POSITIVE {
                0.0
            } else {
                f64::from(f32::from(Bf16::from_f32(v)))
            }
        })
        .collect();
    let params = vec![
        Param::f32(&x),
        Param::bf16(&vec![0f32; PAGES * 1024]).checked(want, 0.0),
    ];
    write_fixture(out,  "cast_to_bf16",  &params)
}

// ---------------------------------------------------------------------------
// Conv and L2
// ---------------------------------------------------------------------------

fn conv_case(out: &Path) -> Result<(), Error> {
    const PAGES: usize = 2;
    let width = PAGES * 32;
    let xs: Vec<Vec<f32>> = (0..4)
        .map(|t| activation(width, 0xc0 + t as u64, 9.4))
        .collect();
    let taps: Vec<f32> = weight(width * conv::TAPS, 0xc8, 0.0349);
    let mut params = Vec::new();
    for x in &xs {
        params.push(Param::f32(&page_grid(x)));
    }
    for t in 0..conv::TAPS {
        let w: Vec<f32> = (0..width).map(|c| taps[c * conv::TAPS + t]).collect();
        params.push(Param::f32(&norm::weight_pages(&w)));
    }
    let mut want = vec![0f32; width];
    for c in 0..width {
        let sum: f32 = (0..conv::TAPS)
            .map(|t| taps[c * conv::TAPS + t] * xs[t][c])
            .sum();
        want[c] = ops::silu(sum);
    }
    params.push(Param::f32(&vec![0f32; PAGES * 1024]));
    let ans = params.len() - 1;
    params[ans] = params[ans].clone().checked(expand_row0(&want), 2e-3);
    write_fixture(out,  "conv_conv_silu",  &params)?;

    const TOKENS: usize = 32;
    let history = conv::TAPS - 1;
    let chunk = activation(TOKENS * width, 0xd0, 9.4);
    let prev: Vec<Vec<f32>> = (0..history)
        .map(|r| activation(width, 0xd4 + r as u64, 9.4))
        .collect();
    let conv_w: Vec<f32> = weight(width * conv::TAPS, 0xd8, 0.0349);
    let w: Vec<Vec<f32>> = (0..conv::TAPS)
        .map(|t| (0..width).map(|c| conv_w[c * conv::TAPS + t]).collect())
        .collect();
    let mut x = vec![0f32; PAGES * 1024];
    let mut h = vec![0f32; PAGES * 1024];
    for p in 0..PAGES {
        for token in 0..TOKENS {
            for j in 0..32 {
                x[p * 1024 + token * 32 + j] = chunk[token * width + p * 32 + j];
            }
        }
        for r in 0..history {
            for j in 0..32 {
                h[p * 1024 + r * 32 + j] = prev[r][p * 32 + j];
            }
        }
    }
    let mut params = vec![Param::f32(&x), Param::f32(&h)];
    for v in &w {
        params.push(Param::f32(&norm::weight_pages(v)));
    }
    params.push(Param::f32(&conv::shift_pages()));
    params.push(Param::f32(&vec![0f32; PAGES * 1024]));
    let ans = params.len() - 1;
    let mut want = vec![0f64; TOKENS * width];
    for token in 0..TOKENS {
        for c in 0..width {
            let sum: f64 = (0..conv::TAPS)
                .map(|t| {
                    let shift = 3 - t;
                    let x = if token >= shift {
                        f64::from(chunk[(token - shift) * width + c])
                    } else {
                        f64::from(prev[token + t][c])
                    };
                    f64::from(conv_w[c * conv::TAPS + t]) * x
                })
                .sum();
            want[token * width + c] = (sum / (1.0 + (-sum).exp())) as f32 as f64;
        }
    }
    let mut want_pages = vec![0f64; PAGES * 1024];
    for p in 0..PAGES {
        for token in 0..TOKENS {
            for j in 0..32 {
                want_pages[p * 1024 + token * 32 + j] = want[token * width + p * 32 + j];
            }
        }
    }
    params[ans] = params[ans].clone().checked(want_pages, 5e-3);
    write_fixture(
        out, 
        "conv_conv_silu_rows", 
        &params)
}

fn l2_case(out: &Path) -> Result<(), Error> {
    const PAGES: usize = 4;
    const CHUNK: usize = 32;
    const NORMALISED: usize = 2;
    let x = activation(PAGES * 32, 0xe0, 9.4);
    let grid = page_grid(&x);
    let per_head = CHUNK / 32;
    let mut want = grid.clone();
    for h in 0..NORMALISED / per_head {
        for row in 0..32 {
            let mut sum = 0f64;
            for p in 0..per_head {
                for j in 0..32 {
                    let v = f64::from(grid[(h * per_head + p) * 1024 + row * 32 + j]);
                    sum += v * v;
                }
            }
            let scale = 1.0 / sum.sqrt().max(f64::from(blocks::EPS));
            for p in 0..per_head {
                for j in 0..32 {
                    let at = (h * per_head + p) * 1024 + row * 32 + j;
                    want[at] = (f64::from(grid[at]) * scale) as f32;
                }
            }
        }
    }
    let params = vec![
        Param::f32(&grid),
        Param::f32(&vec![0f32; PAGES * 1024]).checked(f64s(&want), 1e-2),
    ];
    write_fixture(
        out, 
        "blocks_l2_norm", 
        &params)
}

// ---------------------------------------------------------------------------
// SSM norm+silu
// ---------------------------------------------------------------------------

fn ssm_case(out: &Path, emit_bf16: bool) -> Result<(), Error> {
    const PAGES: usize = 2;
    const HEAD: usize = 32;
    let x = activation(PAGES * 1024, 0xf0, 9.4);
    let z = activation(PAGES * 1024, 0xf1, 9.4);
    let w = norm_weight(1024, 0xf2);
    let per_head = HEAD / 32;
    let heads = PAGES / per_head;
    let mut want = vec![0f32; x.len()];
    for h in 0..heads {
        for row in 0..32 {
            let mut sum = 0f64;
            for p in 0..per_head {
                for j in 0..32 {
                    let v = f64::from(x[(h * per_head + p) * 1024 + row * 32 + j]);
                    sum += v * v;
                }
            }
            let rms = (sum / HEAD as f64 + f64::from(ssm::EPS)).sqrt().recip();
            for p in 0..per_head {
                for j in 0..32 {
                    let idx = (h * per_head + p) * 1024 + row * 32 + j;
                    let silu = f64::from(z[idx]) / (1.0 + (-f64::from(z[idx])).exp());
                    want[idx] =
                        (f64::from(x[idx]) * rms * f64::from(w[p * 1024 + j]) * silu) as f32;
                }
            }
        }
    }
    let mut params = vec![Param::f32(&x), Param::f32(&w), Param::f32(&z)];
    if emit_bf16 {
        params.push(Param::f32(&vec![0f32; PAGES * 1024]).checked(f64s(&want), 1e-2));
        let bf_want: Vec<f64> = want
            .iter()
            .map(|&v| f64::from(f32::from(Bf16::from_f32(v))))
            .collect();
        // A `bf16` answer is one rounding of the body's `f32` value, and the
        // body's `rsqrt`/`exp` run in `f32` while this reference is `f64`: a lane
        // can land on the neighbouring bf16 (one ulp, 0.25 at 32..64). The
        // suite's own 1e-2-of-peak bar is the bound, exactly as the f32 output
        // above and `ssm_norm_silu` (f32) use.
        params.push(Param::bf16(&vec![0f32; PAGES * 1024]).checked(bf_want, 1e-2));
        write_fixture(
            out, 
            "ssm_norm_silu_bf16", 
            &params)
    } else {
        params.push(Param::f32(&vec![0f32; PAGES * 1024]).checked(f64s(&want), 1e-2));
        write_fixture(
            out, 
            "ssm_norm_silu", 
            &params)
    }
}

// ---------------------------------------------------------------------------
// Delta
// ---------------------------------------------------------------------------

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn delta_case(out: &Path) -> Result<(), Error> {
    const STATE: usize = 128;
    const MIXED: usize = 10_240;
    let q = activation(STATE, 0x110, 2.0);
    let k = activation(STATE, 0x111, 2.0);
    let v = activation(STATE, 0x112, 70.0);
    let m = activation(STATE * STATE, 0x113, 1.0);
    let a_log = -0.048f32;
    let dt_bias = 2.79f32;
    let alpha_raw = 0.5f32;
    let beta_raw = 1.0f32;

    let mut mixed = vec![0f32; MIXED];
    mixed[..STATE].copy_from_slice(&q);
    mixed[2048..2048 + STATE].copy_from_slice(&k);
    mixed[4096..4096 + STATE].copy_from_slice(&v);
    let mut state = vec![0f32; 16 * 1024];
    for r in 0..4 {
        for c in 0..4 {
            for i in 0..32 {
                for j in 0..32 {
                    state[(r * 4 + c) * 1024 + i * 32 + j] = m[(r * 32 + i) * STATE + c * 32 + j];
                }
            }
        }
    }
    let scal = |x: f32| vec![x; 1024];
    let params = vec![
        Param::f32(&page_grid(&mixed)),
        Param::f32(&state),
        Param::f32(&scal(a_log)),
        Param::f32(&scal(dt_bias)),
        Param::f32(&scal(alpha_raw)),
        Param::f32(&scal(beta_raw)),
        Param::f32(&vec![0f32; STATE * 32]),
        Param::f32(&vec![0f32; 16 * 1024]),
    ];
    // Oracle: the recurrence in f64 from the same inputs.
    let beta = f64::from(sigmoid(beta_raw));
    let decay = f64::from((a_log * softplus(alpha_raw + dt_bias)).exp());
    let scale = 1.0 / (STATE as f64).sqrt();
    let mut m_new = vec![0f64; STATE * STATE];
    for i in 0..STATE {
        for j in 0..STATE {
            m_new[i * STATE + j] = f64::from(m[i * STATE + j]) * decay;
        }
    }
    let mut mk = vec![0f64; STATE];
    for i in 0..STATE {
        let mut s = 0f64;
        for p in 0..STATE {
            s += m_new[i * STATE + p] * f64::from(k[p]);
        }
        mk[i] = s;
    }
    let mut y = vec![0f64; STATE];
    let mut m2 = vec![0f64; STATE * STATE];
    for i in 0..STATE {
        let d = (f64::from(v[i]) - mk[i]) * beta;
        for j in 0..STATE {
            m2[i * STATE + j] = m_new[i * STATE + j] + d * f64::from(k[j]);
        }
    }
    for i in 0..STATE {
        let mut s = 0f64;
        for p in 0..STATE {
            s += m2[i * STATE + p] * f64::from(q[p]);
        }
        y[i] = s * scale;
    }
    let mut y_idx = Vec::new();
    let mut y_want = Vec::new();
    for i in 0..STATE {
        y_idx.push(((i / 32) * 1024 + i % 32) as u32);
        y_want.push(y[i]);
    }
    let mut m_pages = vec![0f64; 16 * 1024];
    for r in 0..4 {
        for c in 0..4 {
            for i in 0..32 {
                for j in 0..32 {
                    m_pages[(r * 4 + c) * 1024 + i * 32 + j] =
                        m2[(r * 32 + i) * STATE + c * 32 + j];
                }
            }
        }
    }
    let mut params = params;
    let n = params.len();
    params[n - 2] = params[n - 2].clone().checked_idx(y_idx, y_want, 1e-2);
    params[n - 1] = params[n - 1].clone().checked(m_pages, 1e-2);
    write_fixture(out,  "delta_one_head",  &params)
}

// ---------------------------------------------------------------------------
// Fused linear attention (one launch)
// ---------------------------------------------------------------------------

fn fused_scalar_pages(s: &[f32]) -> Vec<f32> {
    let mut pages = vec![0f32; s.len() * 1024];
    for (h, &v) in s.iter().enumerate() {
        for i in 0..1024 {
            pages[h * 1024 + i] = v;
        }
    }
    pages
}

/// One head's row-major `state x state` matrix as the body's `tiles x tiles`
/// page grid (`page r*tiles+c` holds tile `(r,c)`), as `gdn_fused` reads it.
fn fused_state_pages(m: &[f32], state: usize) -> Vec<f32> {
    assert_eq!(m.len(), state * state);
    let tiles = state / 32;
    let mut pages = vec![0f32; tiles * tiles * 1024];
    for r in 0..tiles {
        for c in 0..tiles {
            for i in 0..32 {
                for j in 0..32 {
                    pages[(r * tiles + c) * 1024 + i * 32 + j] = m[(r * 32 + i) * state + c * 32 + j];
                }
            }
        }
    }
    pages
}

/// The fused linear-attention body (`gdn_fused::fused`) at the small shape the
/// compiler gate uses: 16 value heads, grid 4x4. The host reference is the
/// same four stages the body runs: conv+silu, per-head l2, the gated-delta
/// recurrence, and the gated head norm, in f64 from the identical inputs.
fn gdn_fused_case(out: &Path, probe: Option<usize>) -> Result<(), Error> {
    const V_HEADS: usize = 16;
    const K_HEADS: usize = 16;
    const STATE: usize = 128;
    const TILES: usize = 4;
    const GRID_PAGES: usize = 320;

    let px_host: Vec<Vec<f32>> = (0..4)
        .map(|t| activation(GRID_PAGES * 32, 0x120 + t as u64, 2.0))
        .collect();
    let pw_host: Vec<Vec<f32>> = (0..4)
        .map(|t| weight(GRID_PAGES * 32, 0x130 + t as u64, 0.02))
        .collect();
    let state_host = activation(V_HEADS * STATE * STATE, 0x140, 0.5);
    let a_host = weight(V_HEADS, 0x141, 0.05);
    let dt_host = weight(V_HEADS, 0x142, 0.2);
    let alpha_host = weight(V_HEADS, 0x143, 1.0);
    let beta_host = weight(V_HEADS, 0x144, 1.0);
    let pn_host = activation(TILES * 32, 0x145, 1.0);
    let pz_host = activation(V_HEADS * TILES * 32, 0x146, 1.0);

    // ---- stage 1: conv + silu over the 320-page grid ----------------------
    let mut conv = vec![0f64; GRID_PAGES * 32];
    for p in 0..GRID_PAGES {
        for col in 0..32 {
            let mut s = 0f64;
            for t in 0..4 {
                s += f64::from(px_host[t][p * 32 + col]) * f64::from(pw_host[t][p * 32 + col]);
            }
            conv[p * 32 + col] = s / (1.0 + (-s).exp());
        }
    }
    // ---- stage 2: per-head l2 over the first 2*K_HEADS 128-lane rows -------
    let mut normed = conv.clone();
    for head in 0..2 * K_HEADS {
        let at = head * STATE;
        let ss: f64 = conv[at..at + STATE].iter().map(|x| x * x).sum();
        let d = ss.sqrt().max(1e-6);
        for i in 0..STATE {
            normed[at + i] = conv[at + i] / d;
        }
    }
    let q = &normed[..K_HEADS * STATE];
    let k = &normed[K_HEADS * STATE..2 * K_HEADS * STATE];
    // `v` is the V_HEADS rows after q/k, not "the rest" of the grid.
    let v = &conv[2 * K_HEADS * STATE..2 * K_HEADS * STATE + V_HEADS * STATE];

    // ---- stages 3+4: gated delta, then the gated head norm ------------------
    let mut y = vec![0f64; V_HEADS * STATE];
    // The pre-norm scaled delta y `y[i] * 1/sqrt(STATE)`: the stage-3 probe
    // (`fused_upto(16,3)`) publishes exactly this before 3d and stage 4.
    let mut y_pre = vec![0f64; V_HEADS * STATE];
    for hv in 0..V_HEADS {
        let kh = hv % K_HEADS;
        let a = f64::from(a_host[hv]);
        let dt = f64::from(dt_host[hv]);
        let alpha = f64::from(alpha_host[hv]);
        let beta = 1.0 / (1.0 + (-f64::from(beta_host[hv])).exp());
        let decay = (a * ((alpha + dt).exp() + 1.0).ln()).exp();
        let m = &state_host[hv * STATE * STATE..(hv + 1) * STATE * STATE];
        let m_dec: Vec<f64> = m.iter().map(|&x| f64::from(x) * decay).collect();
        let mut mk = vec![0f64; STATE];
        for i in 0..STATE {
            let mut s = 0f64;
            for j in 0..STATE {
                s += m_dec[i * STATE + j] * k[kh * STATE + j];
            }
            mk[i] = s;
        }
        let d: Vec<f64> = (0..STATE)
            .map(|i| (v[hv * STATE + i] - mk[i]) * beta)
            .collect();
        let mut acc = 0f64;
        for i in 0..STATE {
            let mut s = 0f64;
            for j in 0..STATE {
                s += (m_dec[i * STATE + j] + d[i] * k[kh * STATE + j]) * q[kh * STATE + j];
            }
            y[hv * STATE + i] = s * (1.0 / (STATE as f64).sqrt());
            y_pre[hv * STATE + i] = y[hv * STATE + i];
            acc += y[hv * STATE + i] * y[hv * STATE + i];
        }
        let r = 1.0 / (acc / STATE as f64 + 1e-6).sqrt();
        for i in 0..STATE {
            let w = f64::from(pn_host[i]);
            let z = f64::from(pz_host[hv * TILES * 32 + i]);
            let sig = 1.0 / (1.0 + (-z).exp());
            y[hv * STATE + i] = y[hv * STATE + i] * r * w * z * sig;
        }
    }

    // The answer page grid: page `hv*TILES + r` row 0 is the head's row `r`.
    let mut idx = Vec::with_capacity(V_HEADS * TILES * 32);
    let mut want = Vec::with_capacity(V_HEADS * TILES * 32);
    let mut want_pre = Vec::with_capacity(V_HEADS * TILES * 32);
    for p in 0..V_HEADS * TILES {
        for col in 0..32 {
            idx.push((p * 1024 + col) as u32);
            want.push(y[p * 32 + col]);
            want_pre.push(y_pre[p * 32 + col]);
        }
    }

    let mut state_grid = Vec::with_capacity(V_HEADS * TILES * TILES * 1024);
    for hv in 0..V_HEADS {
        state_grid.extend(fused_state_pages(
            &state_host[hv * STATE * STATE..(hv + 1) * STATE * STATE],
            STATE,
        ));
    }

    let mut params = Vec::new();
    for t in 0..4 {
        params.push(Param::f32(&page_grid(&px_host[t])));
    }
    for t in 0..4 {
        params.push(Param::f32(&page_grid(&pw_host[t])));
    }
    params.push(Param::f32(&state_grid));
    for s in [&a_host, &dt_host, &alpha_host, &beta_host] {
        params.push(Param::f32(&fused_scalar_pages(s)));
    }
    params.push(Param::f32(&page_grid(&pn_host)));
    params.push(Param::f32(&page_grid(&pz_host)));
    if let Some(upto) = probe {
        // `fused_upto(16,3)` publishes the stage-3 delta y, `fused_upto(16,7)`
        // the 3d `%bc[Y_FOLD]` ring page; both are the pre-norm scaled delta y.
        // `%pyb` is never written, so it carries no check.
        let name = match upto {
            3 => "gdn_fused_s3_h16",
            7 => "gdn_fused_y3d_h16",
            other => panic!("gdn_fused probe {other}"),
        };
        params.push(
            Param::f32(&vec![0f32; V_HEADS * TILES * 1024])
                .checked_idx(idx.clone(), want_pre.clone(), 1e-2),
        );
        if upto == 7 {
            // `7` also publishes `Y_SCALE` to `%pyb`.
            params.push(
                Param::bf16(&vec![0f32; V_HEADS * TILES * 1024]).checked_idx(idx, want_pre, 1e-2),
            );
        } else {
            params.push(Param::bf16(&vec![0f32; V_HEADS * TILES * 1024]));
        }
        return write_fixture(out,  name,  &params);
    }
    params.push(
        Param::f32(&vec![0f32; V_HEADS * TILES * 1024]).checked_idx(idx.clone(), want.clone(), 1e-2),
    );
    params.push(
        Param::bf16(&vec![0f32; V_HEADS * TILES * 1024]).checked_idx(idx, want, 1e-2),
    );
    write_fixture(out,  "gdn_fused_h16",  &params)
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

fn attn_case(out: &Path) -> Result<(), Error> {
    const H: usize = 2;
    const KVH: usize = 1;
    const D: usize = 32;
    const MAX: usize = 64;
    let dc = D / 32;
    for n in [1usize, 33] {
        let q = activation(H * D, 0x120 + n as u64, 2.0);
        let gate = activation(H * D, 0x130 + n as u64, 1.0);
        let q_pages = page_grid(&q);
        let g_pages = page_grid(&gate);
        let mut qg = vec![0f32; H * 2 * D * 32];
        for hd in 0..H {
            for c in 0..dc {
                let src = (hd * dc + c) * 1024;
                let q_dst = (hd * 2 * dc + c) * 1024;
                let g_dst = q_dst + dc * 1024;
                qg[q_dst..q_dst + 1024].copy_from_slice(&q_pages[src..src + 1024]);
                qg[g_dst..g_dst + 1024].copy_from_slice(&g_pages[src..src + 1024]);
            }
        }
        let mut kc_flat = vec![0f32; n * KVH * D];
        let mut vc_flat = vec![0f32; n * KVH * D];
        for t in 0..n {
            let k = activation(KVH * D, 0x140 + t as u64, 2.0);
            let v = activation(KVH * D, 0x180 + t as u64, 2.0);
            kc_flat[t * KVH * D..(t + 1) * KVH * D].copy_from_slice(&k);
            vc_flat[t * KVH * D..(t + 1) * KVH * D].copy_from_slice(&v);
        }
        let per_pos = attn::per_position(KVH, D);
        let rows_n = attn::cache_rows(KVH, D, MAX);
        let mut kc_rows = vec![0f32; rows_n * 32];
        let mut vc_rows = vec![0f32; rows_n * 32];
        for t in 0..n {
            for c in 0..per_pos {
                let at = (t * per_pos + c) * 32;
                kc_rows[at..at + 32]
                    .copy_from_slice(&kc_flat[t * KVH * D + c * 32..t * KVH * D + c * 32 + 32]);
                vc_rows[at..at + 32]
                    .copy_from_slice(&vc_flat[t * KVH * D + c * 32..t * KVH * D + c * 32 + 32]);
            }
        }
        let pix = attn::cache_index_pages(KVH, D, MAX);
        let nb = n.div_ceil(32);
        let short = attn::mask_pages(n, nb);
        let mut corr = vec![0f32; (attn::max_blocks(MAX) + 1) * 1024];
        corr[..short.len()].copy_from_slice(&short);
        let params = vec![
            Param::f32(&q_pages),
            Param::f32(&qg),
            Param::f32(&kc_rows),
            Param::f32(&vc_rows),
            Param::i32(&pix),
            Param::f32(&corr),
            Param::f32(&vec![1f32; 1024]),
            Param::i32(&[0]),
            Param::i32(&[n as i32]),
            Param::f32(&vec![0f32; H * D * 32]),
        ];
        let want = attn::attention_reference(&q, &gate, &kc_flat, &vc_flat, H, KVH, D, n);
        let mut out_idx = Vec::new();
        let mut out_want = Vec::new();
        for p in 0..H * D / 32 {
            for j in 0..32 {
                out_idx.push((p * 1024 + j) as u32);
                out_want.push(f64::from(want[p * 32 + j]));
            }
        }
        let mut params = params;
        params[9] =
            params[9]
                .clone()
                .checked_idx(out_idx, out_want, if n == 1 { 1e-2 } else { 5e-1 });
        write_fixture(
            out, 
            &format!("attn_gate_qg_band_masked_n{n}"), 
            &params)?;
    }

    // rope_q_cache_append
    const RD: usize = 64;
    const ROT: usize = 64;
    const RK: usize = 1;
    const RMAX: usize = 64;
    const QP: usize = 2;
    let pos = 3usize;
    let theta = 1e7f32;
    let q = activation(QP * 32, 0x1a0, 9.4);
    let k = activation(RK * RD, 0x1a1, 9.4);
    let v = activation(RK * RD, 0x1a2, 9.4);
    let cache_rows = attn::cache_rows(RK, RD, RMAX);
    let kc = vec![0f32; cache_rows * 32];
    let vc = vec![0f32; cache_rows * 32];
    let params = vec![
        Param::f32(&page_grid(&q)),
        Param::f32(&page_grid(&k)),
        Param::f32(&page_grid(&v)),
        Param::f32(&attn::rope_freq_pages(ROT, theta)),
        Param::f32(&attn::pos_rows_page(pos, 32)),
        Param::f32(&[pos as f32]),
        Param::i32(&[pos as i32]),
        Param::f32(&kc),
        Param::f32(&vc),
        Param::f32(&vec![0f32; QP * 1024]),
    ];
    let q_heads = QP / (RD / 32);
    let want_q = attn::rope_reference(&q, q_heads, RD, ROT, theta, pos);
    let want_k = attn::rope_reference(&k, RK, RD, ROT, theta, pos);
    let at = pos * attn::per_position(RK, RD) * 32;
    let mut params = params;
    params[9] = params[9].clone().checked(expand_row0(&want_q), 1e-2);
    let mut kc_want = vec![0f64; cache_rows * 32];
    for j in 0..RK * RD {
        kc_want[at + j] = f64::from(want_k[j]);
    }
    params[7] = params[7].clone().checked(kc_want, 1e-2);
    let mut vc_want = vec![0f64; cache_rows * 32];
    for j in 0..RK * RD {
        vc_want[at + j] = f64::from(v[j]);
    }
    params[8] = params[8].clone().checked(vc_want, 0.0);
    write_fixture(
        out, 
        "attn_rope_q_cache_append", 
        &params)?;

    // rope_cache_norm_append
    let pos = 5usize;
    let k = activation(RK * RD, 0x1b0, 9.4);
    let v = activation(RK * RD, 0x1b1, 9.4);
    let w = norm_weight(RD, 0x1b2);
    let kc = vec![0f32; cache_rows * 32];
    let vc = vec![0f32; cache_rows * 32];
    let kn = attn::head_norm_reference(&k, &w, RK, RD, 1e-6);
    let want_k = attn::rope_reference(&kn, RK, RD, ROT, theta, pos);
    let at = pos * attn::per_position(RK, RD) * 32;
    let mut kc_want = vec![0f64; cache_rows * 32];
    for j in 0..RK * RD {
        kc_want[at + j] = f64::from(want_k[j]);
    }
    let mut vc_want = vec![0f64; cache_rows * 32];
    for j in 0..RK * RD {
        vc_want[at + j] = f64::from(v[j]);
    }
    let params = vec![
        Param::f32(&page_grid(&k)),
        Param::f32(&page_grid(&v)),
        Param::f32(&attn::weight_pages(&w)),
        Param::f32(&attn::rope_freq_pages(ROT, theta)),
        Param::f32(&attn::pos_rows_page(pos, 32)),
        Param::i32(&[pos as i32]),
        Param::f32(&kc).checked(kc_want, 1e-2),
        Param::f32(&vc).checked(vc_want, 0.0),
        Param::f32(&vec![0f32; 1024]),
    ];
    write_fixture(
        out, 
        "attn_rope_cache_norm_append", 
        &params)?;

    // head_norm_qg_band
    const HH: usize = 2;
    const HD: usize = 64;
    let hdc = HD / 32;
    let q = activation(HH * HD, 0x1c0, 2.0);
    let gate = activation(HH * HD, 0x1c1, 1.0);
    let q_pages = page_grid(&q);
    let g_pages = page_grid(&gate);
    let mut qg = vec![0f32; HH * 2 * HD * 32];
    for hd in 0..HH {
        for c in 0..hdc {
            let src = (hd * hdc + c) * 1024;
            let q_dst = (hd * 2 * hdc + c) * 1024;
            let g_dst = q_dst + hdc * 1024;
            qg[q_dst..q_dst + 1024].copy_from_slice(&q_pages[src..src + 1024]);
            qg[g_dst..g_dst + 1024].copy_from_slice(&g_pages[src..src + 1024]);
        }
    }
    let w = norm_weight(HD, 0x1c2);
    let want = attn::head_norm_reference(&q, &w, HH, HD, 1e-6);
    let mut h_idx = Vec::new();
    let mut h_want = Vec::new();
    for p in 0..HH * HD / 32 {
        for j in 0..32 {
            h_idx.push((p * 1024 + j) as u32);
            h_want.push(f64::from(want[p * 32 + j]));
        }
    }
    let params = vec![
        Param::f32(&qg),
        Param::f32(&attn::weight_pages(&w)),
        Param::f32(&vec![0f32; HH * HD * 32]).checked_idx(h_idx, h_want, 1e-2),
    ];
    write_fixture(
        out, 
        "attn_head_norm_qg_band", 
        &params)?;

    // mask_page_writer and pos_page_device
    let max_len = 64usize;
    let max_blocks = attn::max_blocks(max_len);
    for pos in [0usize, 33] {
        let len = pos + 1;
        let blocks = len.div_ceil(32);
        let index = attn::index_page();
        let ones = vec![1f32; 1024];
        let want_pos = attn::pos_rows_page(pos, 32);
        let pos_params = vec![
            Param::i32(&index),
            Param::f32(&[pos as f32]),
            Param::f32(&vec![0f32; 1024]).checked_f32(want_pos, 0.0),
        ];
        write_fixture(
            out, 
            &format!("attn_pos_page_device_pos{pos}"), 
            &pos_params)?;
        let want_mask = attn::mask_pages(len, blocks);
        let mut m_idx = Vec::new();
        let mut m_want = Vec::new();
        for i in 1024..(blocks + 1) * 1024 {
            m_idx.push(i as u32);
            m_want.push(f64::from(want_mask[i]));
        }
        let mask_params = vec![
            Param::i32(&index),
            Param::i32(&[len as i32]),
            Param::f32(&ones),
            Param::f32(&vec![0f32; (max_blocks + 1) * 1024]).checked_idx(m_idx, m_want, 0.0),
        ];
        write_fixture(
            out, 
            &format!("attn_mask_page_writer_len{len}"), 
            &mask_params)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

fn embed_case(out: &Path) -> Result<(), Error> {
    const ROWS: usize = 64;
    const COLS: usize = 64;
    const BLOCKS: usize = COLS / 32;
    let values = weight(ROWS * COLS, 0x1d0, 0.015);
    let words = bfp8::pack_row_pages(&values, ROWS, COLS);
    let tok = 37usize;
    let want: Vec<f64> = bfp8::decode_row(&words, COLS, tok)
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let params = vec![
        Param::bf8_page_words(&words),
        Param::bf16_bits(&embed::selectors()),
        Param::f32(&embed::mask()),
        Param::i32(&[tok as i32]),
        Param::f32(&vec![0f32; BLOCKS * 1024]),
    ];
    let mut params = params;
    let mut e_idx = Vec::new();
    let mut e_want = Vec::new();
    for kb in 0..BLOCKS {
        for lane in 0..32 {
            e_idx.push((kb * 1024 + lane) as u32);
            e_want.push(want[kb * 32 + lane]);
        }
    }
    params[4] = params[4].clone().checked_idx(e_idx, e_want, 1e-6);
    write_fixture(
        out, 
        "embed_gather_bfp8", 
        &params)?;

    const M: usize = 3;
    let ids = [0i32, 17, 63];
    let mut want = Vec::new();
    for &id in &ids {
        want.extend(
            bfp8::decode_row(&words, COLS, id as usize)
                .iter()
                .map(|&v| f64::from(v)),
        );
    }
    // The builder packs the M ids into `tiles = ceil(M/32)` token tiles, so the
    // answer is tile-major: page `kb` holds the tile's `M` rows, row `r` the
    // `r`th id. (This is the layout every consumer reads; the old fixture wrote
    // one page per (row, block) and was not the builder's output.)
    let tiles = M.div_ceil(32);
    let out_pages = tiles * BLOCKS;
    let params = vec![
        Param::bf8_page_words(&words),
        Param::bf16_bits(&embed::selectors()),
        Param::f32(&embed::mask()),
        Param::i32(&embed::id_page(&ids)[..tiles * 32]),
        Param::f32(&vec![0f32; out_pages * 1024]),
        Param::zero(Dt::F32, 1024),
    ];
    let mut params = params;
    let mut want_pages = vec![0f64; out_pages * 1024];
    for r in 0..M {
        for kb in 0..BLOCKS {
            for lane in 0..32 {
                want_pages[kb * 1024 + r * 32 + lane] = want[r * BLOCKS * 32 + kb * 32 + lane];
            }
        }
    }
    params[4] = params[4].clone().checked(want_pages, 0.0);
    write_fixture(
        out, 
        "embed_gather_rows_bfp8", 
        &params)
}

// ---------------------------------------------------------------------------
// gdn_chunk prep/scan
// ---------------------------------------------------------------------------

fn matrix_pages(m: &[f64], rows: usize, cols: usize) -> Vec<f32> {
    let (rt, ct) = (rows / 32, cols / 32);
    let mut pages = vec![0f32; rt * ct * 1024];
    for r in 0..rt {
        for c in 0..ct {
            for i in 0..32 {
                for j in 0..32 {
                    pages[(r * ct + c) * 1024 + i * 32 + j] =
                        m[(r * 32 + i) * cols + c * 32 + j] as f32;
                }
            }
        }
    }
    pages
}

fn vector_pages(x: &[f64]) -> Vec<f32> {
    let mut pages = vec![0f32; x.len() * 32];
    for t in 0..x.len() / 32 {
        for j in 0..32 {
            pages[t * 1024 + j] = x[t * 32 + j] as f32;
        }
    }
    pages
}

fn gdn_eye_page() -> Vec<f32> {
    let mut p = vec![0f32; 1024];
    for i in 0..32 {
        p[i * 32 + i] = 1.0;
    }
    p
}

struct GdnPrep {
    v_beta: Vec<f64>,
    nkd: Vec<f64>,
    t_inv: Vec<f64>,
    intra: Vec<f64>,
    q_decay: Vec<f64>,
    k_dec_t: Vec<f64>,
    dl: f64,
}

fn gdn_mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0f64;
            for p in 0..n {
                s += a[i * n + p] * b[p * n + j];
            }
            c[i * n + j] = s;
        }
    }
    c
}

fn gdn_inverse_unit_lower(l: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0f64; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    let mut power = out.clone();
    for _ in 1..n {
        power = gdn_mul(&power, l, n);
        for i in 0..n * n {
            out[i] += power[i];
        }
    }
    out
}

fn gdn_reference_prep(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g: &[f64],
    beta: &[f64],
    c: usize,
    kdim: usize,
) -> GdnPrep {
    let mut decay = vec![0f64; c];
    let mut acc = 0f64;
    for t in 0..c {
        acc += g[t];
        decay[t] = acc;
    }
    let g_sum = acc;
    let dl = g_sum.exp();
    let decay_exp: Vec<f64> = decay.iter().map(|d| d.exp()).collect();
    let decayfac: Vec<f64> = decay.iter().map(|d| (g_sum - d).exp()).collect();
    let mut lmask = vec![0f64; c * c];
    for i in 0..c {
        for j in 0..=i {
            lmask[i * c + j] = (decay[i] - decay[j]).exp();
        }
    }
    let mut v_beta = vec![0f64; c * kdim];
    let mut k_beta = vec![0f64; c * kdim];
    for t in 0..c {
        for p in 0..kdim {
            v_beta[t * kdim + p] = v[t * kdim + p] * beta[t];
            k_beta[t * kdim + p] = k[t * kdim + p] * beta[t];
        }
    }
    let mut negn = vec![0f64; c * c];
    for i in 0..c {
        for j in 0..c {
            if i > j {
                let mut dot = 0f64;
                for p in 0..kdim {
                    dot += k_beta[i * kdim + p] * k[j * kdim + p];
                }
                negn[i * c + j] = -dot * lmask[i * c + j];
            }
        }
    }
    let t_inv = gdn_inverse_unit_lower(&negn, c);
    let mut intra = vec![0f64; c * c];
    for i in 0..c {
        for j in 0..c {
            if i >= j {
                let mut dot = 0f64;
                for p in 0..kdim {
                    dot += q[i * kdim + p] * k[j * kdim + p];
                }
                intra[i * c + j] = dot * lmask[i * c + j];
            }
        }
    }
    let mut q_decay = vec![0f64; c * kdim];
    let mut nkd = vec![0f64; c * kdim];
    let mut k_dec_t = vec![0f64; kdim * c];
    for t in 0..c {
        for p in 0..kdim {
            q_decay[t * kdim + p] = q[t * kdim + p] * decay_exp[t];
            nkd[t * kdim + p] = -k_beta[t * kdim + p] * decay_exp[t];
            k_dec_t[p * c + t] = k[t * kdim + p] * decayfac[t];
        }
    }
    GdnPrep {
        v_beta,
        nkd,
        t_inv,
        intra,
        q_decay,
        k_dec_t,
        dl,
    }
}

fn gdn_reference_scan(s: &[f64], p: &GdnPrep, c: usize, dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut diff = vec![0f64; c * dim];
    for i in 0..c {
        for n in 0..dim {
            let mut acc = p.v_beta[i * dim + n];
            for kk in 0..dim {
                acc += p.nkd[i * dim + kk] * s[kk * dim + n];
            }
            diff[i * dim + n] = acc;
        }
    }
    let mut v_new = vec![0f64; c * dim];
    for i in 0..c {
        for n in 0..dim {
            let mut acc = 0f64;
            for j in 0..c {
                acc += p.t_inv[i * c + j] * diff[j * dim + n];
            }
            v_new[i * dim + n] = acc;
        }
    }
    let mut o = vec![0f64; c * dim];
    for i in 0..c {
        for n in 0..dim {
            let mut acc = 0f64;
            for kk in 0..dim {
                acc += p.q_decay[i * dim + kk] * s[kk * dim + n];
            }
            for j in 0..c {
                acc += p.intra[i * c + j] * v_new[j * dim + n];
            }
            o[i * dim + n] = acc;
        }
    }
    let mut s_new = vec![0f64; dim * dim];
    for kk in 0..dim {
        for n in 0..dim {
            let mut acc = p.dl * s[kk * dim + n];
            for j in 0..c {
                acc += p.k_dec_t[kk * c + j] * v_new[j * dim + n];
            }
            s_new[kk * dim + n] = acc;
        }
    }
    (o, s_new)
}

fn gdn_case(out: &Path) -> Result<(), Error> {
    const HEADS: usize = 16;
    const C: usize = 64;
    const DIM: usize = 128;
    let ct = C / 32;
    let kt = DIM / 32;
    let vt = DIM / 32;
    let mut qs = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let mut preps = Vec::new();
    for h in 0..HEADS {
        let mut q = activation(C * DIM, 0x200 + h as u64, 2.0);
        let mut k = activation(C * DIM, 0x240 + h as u64, 2.0);
        let v = activation(C * DIM, 0x280 + h as u64, 27.0);
        let g: Vec<f32> = (0..C)
            .map(|t| (-8.0 + (((t * 37) % 100) as f32 / 100.0) * 8.0) as f32)
            .collect();
        let beta: Vec<f32> = (0..C)
            .map(|t| {
                (1.0 / (1.0 + (-(-2.0 + (((t * 7919) % 2001) as f32 / 2000.0) * 9.3)).exp())) as f32
            })
            .collect();
        for m in [&mut q, &mut k] {
            for row in 0..C {
                let sum: f64 = m[row * DIM..(row + 1) * DIM]
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum();
                let inv = 1.0 / sum.sqrt();
                for c in 0..DIM {
                    m[row * DIM + c] = (f64::from(m[row * DIM + c]) * inv) as f32;
                }
            }
        }
        let q64: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
        let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
        let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
        let g64: Vec<f64> = g.iter().map(|&x| f64::from(x)).collect();
        let b64: Vec<f64> = beta.iter().map(|&x| f64::from(x)).collect();
        preps.push(gdn_reference_prep(&q64, &k64, &v64, &g64, &b64, C, DIM));
        qs.push(q64);
        ks.push(k64);
        vs.push(v64);
        gs.push(g64);
        bs.push(b64);
    }
    let q_pages = ct * kt;
    let k_base = HEADS * q_pages;
    let v_base = 2 * HEADS * q_pages;
    let mut mixed = vec![0f32; (2 * HEADS * kt + 3 * HEADS * vt) * ct * 1024];
    let mut gp = vec![0f32; HEADS * ct * 1024];
    let mut bp = vec![0f32; HEADS * ct * 1024];
    for h in 0..HEADS {
        mixed[h * q_pages * 1024..(h + 1) * q_pages * 1024]
            .copy_from_slice(&matrix_pages(&qs[h], C, DIM));
        mixed[(k_base + h * q_pages) * 1024..(k_base + (h + 1) * q_pages) * 1024]
            .copy_from_slice(&matrix_pages(&ks[h], C, DIM));
        mixed[(v_base + h * ct * vt) * 1024..(v_base + (h + 1) * ct * vt) * 1024]
            .copy_from_slice(&matrix_pages(&vs[h], C, DIM));
        gp[h * ct * 1024..(h + 1) * ct * 1024].copy_from_slice(&vector_pages(&gs[h]));
        bp[h * ct * 1024..(h + 1) * ct * 1024].copy_from_slice(&vector_pages(&bs[h]));
    }
    let mut masks = gdn_chunk::mask_tiles(C);
    // `%ptril` is declared per head (`heads * ct * ct` pages); the other six
    // masks are one page each (`prep_declarations_with`).
    let tril = masks[1].clone();
    let mut all = Vec::new();
    for _ in 0..HEADS {
        all.extend_from_slice(&tril);
    }
    masks[1] = all;
    let mut params = vec![
        Param::f32(&mixed),
        Param::f32(&gp),
        Param::f32(&bp),
        Param::i32(&[0]),
    ];
    for m in &masks {
        params.push(Param::f32(m));
    }
    let mut want = Vec::new();
    for p in 0..7 {
        let mut v = Vec::new();
        for h in 0..HEADS {
            let prep = &preps[h];
            match p {
                0 => v.extend(matrix_pages(&prep.v_beta, C, DIM)),
                1 => v.extend(matrix_pages(&prep.nkd, C, DIM)),
                2 => v.extend(matrix_pages(&prep.t_inv, C, C)),
                3 => v.extend(matrix_pages(&prep.intra, C, C)),
                4 => v.extend(matrix_pages(&prep.q_decay, C, DIM)),
                5 => v.extend(matrix_pages(&prep.k_dec_t, DIM, C)),
                _ => {
                    let mut page = vec![0f32; 1024];
                    page.iter_mut().for_each(|x| *x = prep.dl as f32);
                    v.extend(page);
                }
            }
        }
        want.push(v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>());
    }
    for p in 0..7 {
        let c = params.len();
        params.push(
            Param::f32(&vec![0f32; want[p].len() / 1024 * 1024]).checked(want[p].clone(), 1e-2),
        );
        let _ = c;
    }
    write_fixture(
        out, 
        "gdn_prep_head", 
        &params)?;

    // scan on the prepared values
    let mut sp = vec![0f32; HEADS * kt * vt * 1024];
    let mut init = Vec::new();
    let mut s_want = Vec::new();
    for h in 0..HEADS {
        let st = activation(DIM * DIM, 0x2c0 + h as u64, 15.0);
        let st64: Vec<f64> = st.iter().map(|&x| f64::from(x)).collect();
        sp[h * kt * vt * 1024..(h + 1) * kt * vt * 1024]
            .copy_from_slice(&matrix_pages(&st64, DIM, DIM));
        init.push(st64);
    }
    let mut o_want = Vec::new();
    for h in 0..HEADS {
        let (o, s_new) = gdn_reference_scan(&init[h], &preps[h], C, DIM);
        o_want.extend(matrix_pages(&o, C, DIM).iter().map(|&x| f64::from(x)));
        s_want.extend(matrix_pages(&s_new, DIM, DIM).iter().map(|&x| f64::from(x)));
    }
    // Scan consumes the prep grids; use the same expected prep page grids as
    // the prep fixture's reference (already in `want`).
    let mut scan_params = vec![
        Param::f32(&sp).checked(s_want, 1e-2),
        Param::f32_f64(&want[0]),
        Param::f32_f64(&want[1]),
        Param::f32_f64(&want[2]),
        // The scan text declares `intra` before `q_decay`
        // (`scan_declarations_heads`), the same order the prep writes its
        // outputs, so the prep reference is consumed in that order.
        Param::f32_f64(&want[3]),
        Param::f32_f64(&want[4]),
        Param::f32_f64(&want[5]),
        Param::f32_f64(&want[6]),
        Param::i32(&[0]),
        Param::f32(&gdn_eye_page()),
        Param::f32(&vec![0f32; HEADS * ct * vt * 1024]).checked(o_want, 1e-2),
        Param::f32(&vec![0f32; 1024]),
    ];
    // The device prep writes row-major page grids; the scan expects the same
    // page frames, so the checked arrays above are already in that order.
    let _ = &mut scan_params;
    write_fixture(
        out, 
        "gdn_scan_head", 
        &scan_params)
}

// ---------------------------------------------------------------------------
// prefill gate/beta/row_pick
// ---------------------------------------------------------------------------

fn prefill_case(out: &Path) -> Result<(), Error> {
    const HEADS: usize = 2;
    // `alpha` is `[tokens][heads]` — a token-major page: row `c` is token `c`,
    // column `h` head `h`. The kernel's crossing reads `x[c][h]` (the head's
    // whole token vector), so a fixture that put one token's heads in row 0
    // would leave the off-diagonal faces zero and never exercise a second
    // 16-wide face column.
    const TOKENS: usize = 32;
    let alpha = activation(TOKENS * HEADS, 0x300, 3.0);
    // The gate reference ignores beta; it is sized to the chunk and states
    // nothing (the beta fixture below is its own shape).
    let beta_chunk = vec![0f32; TOKENS * HEADS];
    let beta_raw = activation(32, 0x301, 3.0);
    let a_log = [-0.048f32, -0.03];
    let dt_bias = [2.79f32, 1.25];
    let sel = prefill::selectors();
    let mut alpha_page = vec![0f32; 1024];
    for c in 0..TOKENS {
        for h in 0..HEADS {
            alpha_page[c * 32 + h] = alpha[c * HEADS + h];
        }
    }
    let params = vec![
        Param::f32(&alpha_page),
        Param::f32(&prefill::scalar_pages(&a_log)),
        Param::f32(&prefill::scalar_pages(&dt_bias)),
        Param::f32(&sel),
        Param::f32(&vec![0f32; HEADS * 1024]),
    ];
    let (want_g, _) = prefill::gate_reference(
        &alpha,
        &beta_chunk,
        &a_log,
        &dt_bias,
        TOKENS,
        HEADS,
    );
    // Page `h` is head `h`'s gate for every token: lane `(row, c)` is token
    // `c`'s gate (the same value on all 32 rows).
    let mut g = vec![0f64; HEADS * 1024];
    for h in 0..HEADS {
        for c in 0..TOKENS {
            for row in 0..32 {
                g[h * 1024 + row * 32 + c] = f64::from(want_g[c * HEADS + h]);
            }
        }
    }
    let mut params = params;
    params[4] = params[4].clone().checked(g, 1e-3);
    write_fixture(out,  "prefill_gdn_gate",  &params)?;

    let params = vec![
        Param::f32(&page_grid(&beta_raw)),
        Param::f32(&sel),
        Param::f32(&vec![0f32; HEADS * 1024]),
    ];
    let (_, want_b) = prefill::gate_reference(
        &alpha[..HEADS],
        &beta_raw[..HEADS],
        &a_log,
        &dt_bias,
        1,
        HEADS,
    );
    let mut b = vec![0f64; HEADS * 1024];
    for h in 0..HEADS {
        b[h * 1024..(h + 1) * 1024].fill(f64::from(want_b[h]));
    }
    let mut params = params;
    params[2] = params[2].clone().checked(b, 1e-3);
    write_fixture(out,  "prefill_gdn_beta",  &params)?;
    Ok(())}

// ---------------------------------------------------------------------------
// Step glue and assemble
// ---------------------------------------------------------------------------

fn pack_rows_case(out: &Path) -> Result<(), Error> {
const PP: usize = 32;
let x = activation(PP * 1024, 0x312, 9.4);
let mut want_page = vec![0f64; 1024];
for p in 0..PP {
    for j in 0..32 {
        want_page[p * 32 + j] = f64::from(x[p * 1024 + j]);
    }
}
let params = vec![
    Param::f32(&x),
    Param::f32(&step::pack_selectors()),
    Param::f32(&vec![0f32; 1024]).checked_idx(
        (0..PP as u32 * 32).collect(),
        want_page[..PP * 32].to_vec(),
        0.0,
    ),
];
write_fixture(out,  "step_pack_rows",  &params)?;
    Ok(())
}

fn step_case(out: &Path) -> Result<(), Error> {
    const HEADS: usize = 2;
    let a_vals = activation(HEADS, 0x310, 2.0);
    let b_vals = activation(HEADS, 0x311, 3.0);
    let mut a_page = vec![0f32; 32];
    a_page[..HEADS].copy_from_slice(&a_vals);
    let mut b_page = vec![0f32; 32];
    b_page[..HEADS].copy_from_slice(&b_vals);
    let a_t = page_grid(&a_page);
    let b_t = page_grid(&b_page);
    let sel = step::selectors();
    let mut params = vec![Param::f32(&a_t), Param::f32(&b_t), Param::f32(&sel)];
    for (f, vals) in [(0usize, &a_vals), (1, &b_vals)] {
        let mut want = vec![0f64; HEADS * 1024];
        for h in 0..HEADS {
            // A subnormal operand is flushed by the device's f32 path; the
            // fixture states that representable answer.
            let v = if vals[h].abs() < 1e-38 {
                0.0
            } else {
                f64::from(vals[h])
            };
            want[h * 1024..(h + 1) * 1024].fill(v);
        }
        params.push(Param::f32(&vec![0f32; HEADS * 1024]).checked(want, 1e-6));
        let _ = f;
    }
    write_fixture(
        out, 
        "step_bcast_fields", 
        &params)?;

    pack_rows_case(out)?;

    const SRC: usize = 4;
    const RP: usize = 2;
    let row = 0usize;
    let off = 1usize;
    let flat = activation(SRC * 32, 0x313, 9.4);
    let x = page_grid(&flat);
    let mut want = vec![0f64; RP * 32];
    for p in 0..RP {
        for lane in 0..32 {
            want[p * 32 + lane] = f64::from(x[(off + p) * 1024 + row * 32 + lane]);
        }
    }
    let params = vec![
        Param::f32(&x),
        Param::f32(&step::selectors()[..32768]),
        Param::i32(&[row as i32]),
        Param::i32(&[off as i32]),
        Param::f32(&vec![0f32; RP * 1024]).checked(expand_row0_f64(&want), 1e-2),
    ];
    write_fixture(
        out, 
        "step_row_pick_range", 
        &params)?;

    const TILES: usize = 2;
    const PPT: usize = 2;
    let x = activation(TILES * PPT * 1024, 0x314, 9.4);
    let mut params = vec![Param::f32(&x)];
    for t in 0..TILES {
        params.push(
            Param::f32(&vec![0f32; PPT * 1024]).checked(
                x[t * PPT * 1024..(t + 1) * PPT * 1024]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect(),
                0.0,
            ),
        );
    }
    write_fixture(
        out, 
        "step_split_tiles", 
        &params)?;
    let mut params = Vec::new();
    for t in 0..TILES {
        params.push(Param::f32(&x[t * PPT * 1024..(t + 1) * PPT * 1024]));
    }
    params.push(Param::f32(&vec![0f32; TILES * PPT * 1024]).checked(f64s(&x), 0.0));
    write_fixture(
        out, 
        "step_join_tiles", 
        &params)?;

    const DST: usize = 6;
    let row = 4usize;
    let off = 1usize;
    let src = activation(SRC * 1024, 0x315, 9.4);
    let dst = activation(DST * 1024, 0x316, 9.4);
    let mut want = dst.clone();
    for p in 0..SRC {
        for lane in 0..32 {
            want[((off + p) * 32 + row) * 32 + lane] = src[p * 1024 + lane];
        }
    }
    let params = vec![
        Param::f32(&src),
        Param::i32(&[row as i32]),
        Param::i32(&[off as i32]),
        Param::f32(&dst).checked(f64s(&want), 0.0),
        Param::zero(Dt::F32, 1024),
    ];
    write_fixture(out,  "step_place_row",  &params)?;

    // The builder's `%px` declares `src_pages` pages, so the offset must stay
    // in range: `off = 0`, four source pages (the known offset form is a
    // recorded builder defect, not a value gate).
    let hoff = 0usize;
    let nsrc = SRC;
    let hsrc = activation(nsrc * 1024, 0x317, 9.4);
    let mut want = vec![0f64; SRC * 1024];
    for p in 0..SRC {
        for j in 0..3 {
            for lane in 0..32 {
                want[p * 1024 + j * 32 + lane] =
                    f64::from(hsrc[(hoff + p) * 1024 + (29 + j) * 32 + lane]);
            }
        }
    }
    let params = vec![
        Param::f32(&hsrc),
        Param::i32(&[hoff as i32]),
        Param::f32(&vec![0f32; SRC * 1024]).checked(want, 0.0),
    ];
    write_fixture(
        out, 
        "step_history_rows", 
        &params)?;

    let ring_pages = 2usize;
    let hsrc = activation(SRC * 1024, 0x318, 9.4);
    let mut want = vec![0f64; ring_pages * 32];
    for p in 0..ring_pages {
        for lane in 0..32 {
            want[p * 32 + lane] = f64::from(hsrc[(off + p) * 1024 + row * 32 + lane]);
        }
    }
    let params = vec![
        Param::f32(&hsrc),
        Param::i32(&[row as i32]),
        Param::i32(&[off as i32]),
        Param::f32(&vec![0f32; ring_pages * 1024]).checked(expand_row0_f64(&want), 0.0),
    ];
    write_fixture(
        out, 
        "step_ring_row", 
        &params)?;

    const T2: usize = 2;
    const CT: usize = 1;
    const KH: usize = 1;
    const VH: usize = 1;
    const KT: usize = 1;
    const VT: usize = 1;
    let p = 2 * KH * KT + VH * VT;
    let x: Vec<f32> = activation(T2 * p * 1024, 0x319, 9.4);
    let map = [0usize, 1, 2];
    let mut want = Vec::new();
    for &s in &map {
        want.extend(x[s * 1024..(s + 1) * 1024].iter().map(|&v| f64::from(v)));
    }
    let params = vec![
        Param::f32(&x),
        Param::f32(&vec![0f32; (CT * p) * 1024]).checked(want, 0.0),
    ];
    write_fixture(
        out, 
        "step_mixed_qkv", 
        &params)?;
    const GROUPS: usize = 1;
    let fields = 8usize;
    let a = activation(GROUPS * fields * 1024, 0x31b, 9.4);
    let b = activation(GROUPS * fields * 1024, 0x31c, 9.4);
    let mut want = vec![0f64; GROUPS * fields * 1024];
    for g in 0..GROUPS {
        for f in 0..4 {
            for j in 0..1024 {
                want[(g * fields + f) * 1024 + j] = f64::from(a[(g * fields + f) * 1024 + j]);
                want[(g * fields + 4 + f) * 1024 + j] =
                    f64::from(b[(g * fields + 4 + f) * 1024 + j]);
            }
        }
    }
    let params = vec![
        Param::f32(&a),
        Param::f32(&b),
        Param::f32(&vec![0f32; GROUPS * fields * 1024]).checked(want, 0.0),
    ];
    write_fixture(
        out, 
        "assemble_n", 
        &params)
}
