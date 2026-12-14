// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! The host-side value and reference helpers the fixture generator calls.
//!
//! These are the same `f32`/`f64` functions the model-side generator used, so
//! `gen_qwen_fixtures` writes the same parameter bytes and the same reference
//! vectors without depending on the model tree. They are pure: no device, no
//! kernel text, no checkpoint file.

pub mod attn {
    pub fn attention_reference(
        q: &[f32],
        gate: &[f32],
        kc: &[f32],
        vc: &[f32],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        len: usize,
    ) -> Vec<f32> {
        assert_eq!(q.len(), heads * head_dim, "the q grid");
        assert_eq!(gate.len(), heads * head_dim, "the gate grid");
        assert_eq!(kc.len(), len * kv_heads * head_dim, "the k cache");
        assert_eq!(vc.len(), len * kv_heads * head_dim, "the v cache");
        let per = heads / kv_heads;
        let mut out = vec![0f32; heads * head_dim];
        let mut scores = vec![0f32; len];
        for hd in 0..heads {
            let kv = hd / per;
            let qh = &q[hd * head_dim..(hd + 1) * head_dim];
            let mut peak = f32::NEG_INFINITY;
            for t in 0..len {
                let kh = &kc[t * kv_heads * head_dim + kv * head_dim
                    ..t * kv_heads * head_dim + (kv + 1) * head_dim];
                let mut dot = 0f32;
                for i in 0..head_dim {
                    dot += qh[i] * kh[i];
                }
                scores[t] = dot / (head_dim as f32).sqrt();
                peak = peak.max(scores[t]);
            }
            let mut norm = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - peak).exp();
                norm += *s;
            }
            let out = &mut out[hd * head_dim..(hd + 1) * head_dim];
            for t in 0..len {
                let p = scores[t] / norm;
                let vh = &vc[t * kv_heads * head_dim + kv * head_dim
                    ..t * kv_heads * head_dim + (kv + 1) * head_dim];
                for i in 0..head_dim {
                    out[i] += p * vh[i];
                }
            }
            for i in 0..head_dim {
                out[i] *= 1.0 / (1.0 + (-gate[hd * head_dim + i]).exp());
            }
        }
        out
    }

    pub fn cache_index_pages(kv_heads: usize, head_dim: usize, max_len: usize) -> Vec<i32> {
        let per_pos = per_position(kv_heads, head_dim);
        let dchunks = head_dim / 32;
        let blocks = max_blocks(max_len);
        let mut pages = vec![0i32; blocks * kv_heads * dchunks * 1024];
        for b in 0..blocks {
            for kv in 0..kv_heads {
                for d in 0..dchunks {
                    let page = (b * kv_heads + kv) * dchunks + d;
                    for r in 0..32 {
                        let t = b * 32 + r;
                        let src = t * per_pos + kv * dchunks + d;
                        pages[page * 1024 + r] = src as i32;
                    }
                }
            }
        }
        pages
    }

    pub fn cache_rows(kv_heads: usize, head_dim: usize, max_len: usize) -> usize {
        cache_positions(max_len) * per_position(kv_heads, head_dim)
    }

    pub fn head_norm_reference(
        x: &[f32],
        w: &[f32],
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Vec<f32> {
        assert_eq!(x.len(), heads * head_dim, "the head grid");
        assert_eq!(w.len(), head_dim, "the head weight");
        let mut out = vec![0f32; x.len()];
        for hd in 0..heads {
            let row = &x[hd * head_dim..(hd + 1) * head_dim];
            let sum: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let rms = (sum / head_dim as f64 + f64::from(eps)).sqrt().recip();
            for i in 0..head_dim {
                out[hd * head_dim + i] = (f64::from(row[i]) * rms * f64::from(w[i])) as f32;
            }
        }
        out
    }

    pub fn index_page() -> Vec<i32> {
        let mut page = vec![0i32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                page[r * 32 + c] = (r * 32 + c) as i32;
            }
        }
        page
    }

    pub fn mask_pages(len: usize, blocks: usize) -> Vec<f32> {
        assert!(
            len > 0 && blocks == len.div_ceil(32),
            "{len} keys are not {blocks} blocks"
        );
        let rem = len - 32 * (blocks - 1);
        let mut pages = vec![0f32; (blocks + 1) * 1024];
        pages[..1024].fill(1.0);
        for block in 0..blocks {
            let r = if block + 1 == blocks { rem } else { 32 };
            let at = (block + 1) * 1024;
            pages[at..at + 1024].copy_from_slice(&mask_page(r));
        }
        pages
    }

    pub fn max_blocks(max_len: usize) -> usize {
        max_len.div_ceil(32)
    }

    pub fn per_position(kv_heads: usize, head_dim: usize) -> usize {
        assert!(
            head_dim % 32 == 0,
            "a head is a whole number of 32-wide rows"
        );
        kv_heads * head_dim / 32
    }

    pub fn pos_rows_page(pos: usize, rows: usize) -> Vec<f32> {
        assert!(rows <= 32, "a page holds 32 token rows, got {rows}");
        let mut page = vec![0f32; 1024];
        for t in 0..rows {
            page[t * 32..t * 32 + 32].fill((pos + t) as f32);
        }
        page
    }

    pub fn rope_freq_pages(rot_dim: usize, theta: f32) -> Vec<f32> {
        assert!(
            rot_dim % 64 == 0,
            "rot_dim {rot_dim} is not a whole number of 32-pair pages"
        );
        let half = rot_dim / 2;
        let chunks = half / 32;
        let mut pages = vec![0f32; chunks * 1024];
        for c in 0..chunks {
            for lane in 0..32 {
                let i = c * 32 + lane;
                let freq = theta.powf(-2.0 * i as f32 / rot_dim as f32);
                for row in 0..32 {
                    pages[c * 1024 + row * 32 + lane] = freq;
                }
            }
        }
        pages
    }

    pub fn rope_reference(
        v: &[f32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
        pos: usize,
    ) -> Vec<f32> {
        assert_eq!(v.len(), heads * head_dim, "the head grid");
        let mut out = v.to_vec();
        for hd in 0..heads {
            let head = &mut out[hd * head_dim..(hd + 1) * head_dim];
            for i in 0..rot_dim / 2 {
                let freq = theta.powf(-2.0 * i as f32 / rot_dim as f32);
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let (a, b) = (head[i], head[i + rot_dim / 2]);
                head[i] = a * cos - b * sin;
                head[i + rot_dim / 2] = a * sin + b * cos;
            }
        }
        out
    }

    pub fn weight_pages(w: &[f32]) -> Vec<f32> {
        assert_eq!(
            w.len() % 32,
            0,
            "a norm weight is a whole number of 32-wide slices"
        );
        let tiles = w.len() / 32;
        let mut pages = vec![0f32; tiles * 1024];
        for t in 0..tiles {
            for row in 0..32 {
                pages[t * 1024 + row * 32..t * 1024 + row * 32 + 32]
                    .copy_from_slice(&w[t * 32..t * 32 + 32]);
            }
        }
        pages
    }

    pub fn cache_positions(max_len: usize) -> usize {
        max_len.div_ceil(32) * 32
    }

    pub fn mask_page(rem: usize) -> Vec<f32> {
        assert!(rem <= 32, "a block holds 32 keys");
        let mut page = vec![-1000f32; 1024];
        for row in 0..rem {
            page[row * 32] = 0.0;
        }
        page
    }
}

pub mod bfp8 {
    pub fn decode_pages(words: &[i32], rows: usize, cols: usize) -> Vec<f32> {
        assert_eq!(rows % 32, 0, "rows are whole tiles, got {rows}");
        assert_eq!(cols % 32, 0, "cols are whole tiles, got {cols}");
        let (ntr, ntc) = (rows / 32, cols / 32);
        assert_eq!(
            words.len(),
            ntr * ntc * 272,
            "words are whole 272-word pages"
        );
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut out = vec![0f32; rows * cols];
        for t in 0..ntr {
            for k in 0..ntc {
                let base = (t * ntc + k) * 1088;
                for m in 0..1024 {
                    let g = m / 16;
                    let got = decode_datum(bytes[base + g], bytes[base + 64 + m]);
                    let r = m / 32;
                    let j = m % 32;
                    let rem = (r * 32 + j) % 512;
                    let lr = t * 32 + (r * 32 + j) / 512 * 16 + (rem % 256) / 16;
                    let lc = k * 32 + (rem / 256) * 16 + (rem % 16);
                    // Stored transposed: swap the within-tile coordinates back.
                    let (rr, cc) = (lr - t * 32, lc - k * 32);
                    out[(t * 32 + cc) * cols + k * 32 + rr] = got;
                }
            }
        }
        out
    }

    pub fn decode_row(words: &[i32], cols: usize, row: usize) -> Vec<f32> {
        assert_eq!(cols % 32, 0, "cols are whole 32-wide blocks, got {cols}");
        let blocks = cols / 32;
        let tiles = (row / 32 + 1) * blocks;
        assert!(
            words.len() >= tiles * 272,
            "row {row} needs {tiles} pages of 272 words, got {}",
            words.len() / 272
        );
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (fr, rr) = ((row % 32) / 16, row % 16);
        let mut out = vec![0f32; cols];
        for kb in 0..blocks {
            let base = ((row / 32) * blocks + kb) * 1088;
            for fc in 0..2usize {
                let g = (fr * 2 + fc) * 16 + rr;
                for cc in 0..16usize {
                    let m = (fr * 2 + fc) * 256 + rr * 16 + cc;
                    out[kb * 32 + fc * 16 + cc] =
                        decode_datum(bytes[base + g], bytes[base + 64 + m]);
                }
            }
        }
        out
    }

    pub fn pack_pages(values: &[f32], rows: usize, cols: usize) -> Vec<i32> {
        pack_pages_oriented(values, rows, cols, true)
    }

    pub fn pack_row_pages(values: &[f32], rows: usize, cols: usize) -> Vec<i32> {
        pack_pages_oriented(values, rows, cols, false)
    }

    pub fn decode_datum(exp: u8, datum: u8) -> f32 {
        let man = datum & 0x7f;
        if man == 0 {
            return 0.0;
        }
        let sign = (datum >> 7) as u32;
        let mut m = man as u32;
        let mut e = exp as u32;
        while m & 0x40 == 0 {
            m <<= 1;
            e -= 1;
        }
        m = (m << 1) & 0x7f;
        f32::from_bits(sign << 31 | e << 23 | m << 16)
    }

    fn pack_pages_oriented(values: &[f32], rows: usize, cols: usize, transpose: bool) -> Vec<i32> {
        assert_eq!(
            values.len(),
            rows * cols,
            "values are the whole logical grid"
        );
        assert_eq!(rows % 32, 0, "rows are whole tiles, got {rows}");
        assert_eq!(cols % 32, 0, "cols are whole tiles, got {cols}");
        let (ntr, ntc) = (rows / 32, cols / 32);
        // Tilize: the repack's `page_image` order (faces row-major, row-major
        // within a face), so consecutive sixteens are the exponent groups.
        // A matmul weight (`transpose`) swaps the source coordinates: the stored
        // tile is W tile (t, k) transposed, because the fused kernel computes
        // `D = B·A` with no transpose of its own. The embedding plane stores the
        // tile as-is so a token is a logical row.
        let mut tilized = vec![0f32; rows * cols];
        for tr in 0..ntr {
            for tc in 0..ntc {
                for fr in 0..2 {
                    for fc in 0..2 {
                        for r in 0..16 {
                            for c in 0..16 {
                                let (lr, lc) = if transpose {
                                    (tr * 32 + fc * 16 + c, tc * 32 + fr * 16 + r)
                                } else {
                                    (tr * 32 + fr * 16 + r, tc * 32 + fc * 16 + c)
                                };
                                let t = ((((tr * ntc + tc) * 2 + fr) * 2 + fc) * 16 + r) * 16 + c;
                                tilized[t] = values[lr * cols + lc];
                            }
                        }
                    }
                }
            }
        }
        let mut pages = vec![0i32; ntr * ntc * 272];
        for (t, tile) in tilized.chunks_exact(1024).enumerate() {
            let page = quantize_tile(tile);
            for (i, chunk) in page.chunks_exact(4).enumerate() {
                pages[t * 272 + i] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        pages
    }

    pub fn quantize_tile(tile: &[f32]) -> Vec<u8> {
        assert_eq!(tile.len(), 1024, "a tile is 1024 datums");
        let mut page = vec![0u8; 1088];
        for (g, group) in tile.chunks_exact(16).enumerate() {
            let bits: Vec<u32> = group.iter().map(|v| v.to_bits()).collect();
            let exps: Vec<i32> = bits.iter().map(|b| ((b >> 23) & 0xff) as i32).collect();
            let shared = *exps.iter().max().unwrap_or(&0);
            page[g] = shared as u8;
            for (j, (&b, &e)) in bits.iter().zip(exps.iter()).enumerate() {
                let shift = shared - e;
                let mut m = if (0..24).contains(&shift) {
                    ((b & 0x7fffff) | 0x800000) >> shift as u32
                } else {
                    0
                };
                let odd = (m >> 17) & 1;
                m = (m + odd + 0xffff) >> 17;
                m = m.min(127);
                let code = if e == 0 || m == 0 {
                    0
                } else {
                    m | ((b >> 31) << 7)
                };
                page[64 + g * 16 + j] = code as u8;
            }
        }
        page
    }
}

pub mod blocks {
    pub const EPS: f32 = 1e-6;
}

pub mod conv {
    pub fn shift_pages() -> Vec<f32> {
        let mut pages = vec![0f32; 2 * TAPS * 1024];
        for t in 0..TAPS {
            let down = 3 - t;
            let mut s = vec![0f32; 1024];
            for row in down..32 {
                s[row * 32 + (row - down)] = 1.0;
            }
            pages[t * 1024..(t + 1) * 1024].copy_from_slice(&s);
            // The history page's rows 3..31 are zero, so an up shift by `t`
            // contributes only the rows still inside the three history rows.
            let mut u = vec![0f32; 1024];
            for row in 0..32 - t {
                u[row * 32 + (row + t)] = 1.0;
            }
            pages[(TAPS + t) * 1024..(TAPS + t + 1) * 1024].copy_from_slice(&u);
        }
        pages
    }

    pub const TAPS: usize = 4;
}

pub mod embed {
    pub fn id_page(ids: &[i32]) -> Vec<i32> {
        assert!(
            ids.len() <= 32,
            "an M-row gather reads one 32-wide id row, got {} ids",
            ids.len()
        );
        let mut page = vec![0i32; 1024];
        page[..ids.len()].copy_from_slice(ids);
        page
    }

    pub fn mask() -> Vec<f32> {
        let mut page = vec![0f32; 1024];
        page[..32].fill(1.0);
        page
    }

    pub fn selectors() -> Vec<crate::Bf16> {
        let mut pages = vec![crate::Bf16::from_f32(0.0); 32 * 1024];
        for r in 0..32 {
            for row in 0..32 {
                pages[r * 1024 + row * 32 + r] = crate::Bf16::from_f32(1.0);
            }
        }
        pages
    }
}

pub mod gdn_chunk {
    pub fn mask_tiles(chunk: usize) -> Vec<Vec<f32>> {
        let ct = tiles(chunk);
        assert!(
            ct == 1 || ct == 2,
            "the masks are written for Ct = 1 or 2, got {ct}"
        );
        vec![
            eye_page(),
            tril_pages(ct),
            ones_page(),
            quadrant_page(0),
            quadrant_page(1),
            quadrant_page(2),
            col0_page(),
        ]
    }

    pub fn col0_page() -> Vec<f32> {
        let mut p = vec![0f32; PAGE];
        for i in 0..32 {
            p[i * 32] = 1.0;
        }
        p
    }

    pub fn eye_page() -> Vec<f32> {
        let mut p = vec![0f32; PAGE];
        for i in 0..32 {
            p[i * 32 + i] = 1.0;
        }
        p
    }

    pub fn ones_page() -> Vec<f32> {
        vec![1f32; PAGE]
    }

    pub fn quadrant_page(which: usize) -> Vec<f32> {
        let mut p = vec![0f32; PAGE];
        for i in 0..32 {
            for j in 0..32 {
                let (qi, qj) = (i / 16, j / 16);
                let keep = match which {
                    0 => qi == 0 && qj == 0,
                    1 => qi == 1 && qj == 1,
                    2 => qi == 1 && qj == 0,
                    _ => unreachable!("three quadrant masks"),
                };
                if keep {
                    p[i * 32 + j] = 1.0;
                }
            }
        }
        p
    }

    fn tiles(n: usize) -> usize {
        assert_eq!(n % 32, 0, "{n} is not a whole number of 32-wide tiles");
        n / 32
    }

    pub fn tril_pages(ct: usize) -> Vec<f32> {
        let mut pages = Vec::with_capacity(ct * ct * PAGE);
        for i in 0..ct {
            for j in 0..ct {
                let mut p = vec![0f32; PAGE];
                match i.cmp(&j) {
                    std::cmp::Ordering::Equal => p.copy_from_slice(&tril_page()),
                    std::cmp::Ordering::Greater => p.iter_mut().for_each(|x| *x = 1.0),
                    std::cmp::Ordering::Less => {}
                }
                pages.extend_from_slice(&p);
            }
        }
        pages
    }

    const PAGE: usize = 1024;

    pub fn tril_page() -> Vec<f32> {
        let mut p = vec![0f32; PAGE];
        for i in 0..32 {
            for j in 0..=i {
                p[i * 32 + j] = 1.0;
            }
        }
        p
    }
}

pub mod norm {
    pub fn weight_pages(w: &[f32]) -> Vec<f32> {
        assert_eq!(
            w.len() % 32,
            0,
            "a norm weight is a whole number of 32-wide slices"
        );
        let tiles = w.len() / 32;
        let mut pages = vec![0f32; tiles * 1024];
        for t in 0..tiles {
            for row in 0..32 {
                pages[t * 1024 + row * 32..t * 1024 + row * 32 + 32]
                    .copy_from_slice(&w[t * 32..t * 32 + 32]);
            }
        }
        pages
    }
}

pub mod ops {
    pub fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    pub fn silu_gate_reference(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
    }
}

pub mod prefill {
    pub fn gate_reference(
        alpha: &[f32],
        beta_raw: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        tokens: usize,
        heads: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(alpha.len(), tokens * heads, "alpha is [tokens][heads]");
        assert_eq!(beta_raw.len(), tokens * heads, "beta is [tokens][heads]");
        assert_eq!(a_log.len(), heads, "one a_log per head");
        assert_eq!(dt_bias.len(), heads, "one dt_bias per head");
        let mut g = vec![0f32; tokens * heads];
        let mut beta = vec![0f32; tokens * heads];
        for t in 0..tokens {
            for h in 0..heads {
                let x = alpha[t * heads + h] + dt_bias[h];
                let softplus = (1.0 + x.exp()).ln();
                g[t * heads + h] = a_log[h] * softplus;
                beta[t * heads + h] = 1.0 / (1.0 + (-beta_raw[t * heads + h]).exp());
            }
        }
        (g, beta)
    }

    pub fn scalar_pages(s: &[f32]) -> Vec<f32> {
        let mut pages = vec![0f32; s.len() * 1024];
        for (h, &v) in s.iter().enumerate() {
            pages[h * 1024..(h + 1) * 1024].fill(v);
        }
        pages
    }

    pub fn selectors() -> Vec<f32> {
        let mut pages = vec![0f32; 32 * 1024];
        for j in 0..32 {
            for row in 0..32 {
                pages[j * 1024 + row * 32 + j] = 1.0;
            }
        }
        pages
    }
}

pub mod q4_0 {
    pub const BLOCKS_PER_PAGE: usize = 8;

    pub const N: usize = 32;

    pub fn pack(nibbles: &[u8], scales: &[f32], n: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
        assert_eq!(
            n % (N * BLOCKS_PER_PAGE),
            0,
            "rows are a multiple of 128, got {n}"
        );
        assert_eq!(k % 32, 0, "k is a multiple of 32, got {k}");
        assert_eq!(nibbles.len(), n * k);
        assert_eq!(scales.len(), (k / 32) * n);
        let nib_pages = (n / (N * BLOCKS_PER_PAGE)) * (k / 32);
        let mut packed = vec![0i32; nib_pages * 1024];
        let sc = pack_scales(scales, n, k);
        for g in 0..n / (N * BLOCKS_PER_PAGE) {
            for kb in 0..k / 32 {
                let page = g * (k / 32) + kb;
                for r in 0..32 {
                    for j in 0..N {
                        let mut word = 0u32;
                        for s in 0..BLOCKS_PER_PAGE {
                            let row = g * (N * BLOCKS_PER_PAGE) + s * N + j;
                            let q = nibbles[row * k + kb * 32 + r] as u32;
                            assert!(q < 16, "nibble {q} out of range");
                            word |= q << (4 * s);
                        }
                        packed[page * 1024 + r * 32 + j] = word as i32;
                    }
                }
            }
        }
        (packed, sc)
    }

    pub fn reference(nibbles: &[u8], scales: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * k];
        for row in 0..n {
            for block in 0..k / 32 {
                let d = scales[block * n + row];
                for j in 0..32 {
                    let q = nibbles[row * k + block * 32 + j] as f32;
                    out[row * k + block * 32 + j] = d * (q - 8.0);
                }
            }
        }
        out
    }

    pub fn pack_scales(scales: &[f32], n: usize, k: usize) -> Vec<f32> {
        assert_eq!(n % N, 0, "rows are a multiple of 32, got {n}");
        assert_eq!(scales.len(), (k / 32) * n);
        let spn = (k / 32).div_ceil(BLOCKS_PER_SCALE_PAGE);
        let mut sc = vec![0f32; (n / N) * spn * 1024];
        for tile in 0..n / N {
            for block in 0..k / 32 {
                let row = (tile * spn + block / BLOCKS_PER_SCALE_PAGE) * 32
                    + block % BLOCKS_PER_SCALE_PAGE;
                for c in 0..N {
                    sc[row * 32 + c] = scales[block * n + tile * N + c];
                }
            }
        }
        sc
    }

    pub const BLOCKS_PER_SCALE_PAGE: usize = 32;
}

pub mod ssm {
    pub const EPS: f32 = 1e-6;
}

pub mod step {
    pub fn pack_selectors() -> Vec<f32> {
        let mut pages = vec![0f32; 32 * 1024];
        for p in 0..32 {
            pages[p * 1024 + p * 32] = 1.0;
        }
        pages
    }

    pub fn selectors() -> Vec<f32> {
        let mut pages = vec![0f32; 33 * 1024];
        for j in 0..32 {
            for c in 0..32 {
                pages[j * 1024 + j * 32 + c] = 1.0;
            }
        }
        // `E @ t` has every row equal to `t`'s row 0, so the broadcast takes row 0
        // of a projection page and never the GEMM's unused rows below it.
        for r in 0..32 {
            pages[32 * 1024 + r * 32] = 1.0;
        }
        pages
    }
}
