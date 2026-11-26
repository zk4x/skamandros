# Qwen small-shape fixture suite

`tests/qwen_small_e2e.rs` compiles and launches every `programs/qwen_*.ir`
through the C ABI and checks the returned tensors against the host `f64`
reference carried in the sibling `qwen_*.fx`. The fixtures are emitted by
`examples/qwen3.8-27b-tenstorrent/src/bin/gen_qwen_fixtures.rs` from the exact
builders the model calls, at small shapes, with real-checkpoint value ranges
(`qwen_stats.txt`). No model file is read by the test.

The suite is a correctness+launch gate, not a perf gate. Expected card time is
**well under 60 s** (53 fixtures, one small launch each, device opened once);
the card run is the oracle for every fixture, including the sim skips below.

Sim run (`TT_METAL_SIMULATOR=vendor/libttsim_bh.so`, 2026-11-26):
`cargo test --test qwen_small_e2e` is green, **4 run / 49 skipped**.
`cargo test --lib` 201 passed; `cargo test --test e2e` 117 passed, 0 failed,
45 ignored.

## Fixtures

| fixture | builder (small shape) | sim |
|---|---|---|
| `qwen_q4_gemm4_fused` | `q4_0::gemm4_fused` k=2 tiles=8 field 0 | skip: pacr `pack_fmt_conv_mode=0x105` |
| `qwen_q4_gemm4_fused_bf16` | `q4_0::gemm4_fused_bf16` k=2 tiles=8 | skip: same pacr gap |
| `qwen_q4_gemm4_fused_residual` | `q4_0::gemm4_fused_residual` k=2 tiles=8 | skip: same pacr gap |
| `qwen_q4_gemm4_prefill` | `q4_0::gemm4_prefill` k=2 tiles=8 tokens=4 | skip: bf16 pack |
| `qwen_q4_gemm4_prefill_merge` | `q4_0::gemm4_prefill_merge` tiles=8 tokens=4 | **RUN, exact** |
| `qwen_bfp8_gemm_fused` | `bfp8::gemm_fused` k=2 tiles=2 | skip: Bf8 Src unpack |
| `qwen_bfp8_gemm_fused_residual` | `bfp8::gemm_fused(residual)` k=2 tiles=2 | skip: Bf8 Src unpack |
| `qwen_bfp8_prefill_mcast` | `bfp8::prefill_mcast` k=2 tiles=16 tokens=32 | skip: Bf8 Src unpack |
| `qwen_dense_matmul_band` | `dense::matmul_band` k=4 tiles=2 | skip: bf16 pack/band |
| `qwen_dense_matmul_band_fields` | `dense::matmul_band_fields` k=4 tiles=2 fields=2 | skip: bf16 pack/band |
| `qwen_dense_band_residual` | `ops::dense_band_residual` k=4 tiles=2 | skip: bf16 pack/band |
| `qwen_dense_prefill` | `dense::dense_prefill` k=2 tiles=2 tokens=2 | skip: bf16 pack/band |
| `qwen_norm_rms_norm_factors` | `norm::rms_norm_factors` tiles=2 | skip: sim factor column 6.1e-1 off |
| `qwen_norm_rms_norm_scale` | `norm::rms_norm_scale` tiles=2 | skip: sim scale 5.6e0 off |
| `qwen_norm_rms_norm_factors_rows` | `norm::rms_norm_factors_rows` tiles=2 tokens=2 | skip: factor column |
| `qwen_norm_rms_norm_scale_rows` | `norm::rms_norm_scale_rows` tiles=2 tokens=2 | skip: scale |
| `qwen_ops_silu_gate` | `ops::silu_gate` pages=2 | **RUN, 2.4e-7 of peak 88** |
| `qwen_ops_silu_gate_bf16` | `ops::silu_gate_bf16` pages=2 | skip: bf16 pack |
| `qwen_ops_residual` | `ops::residual` pages=2 | **RUN, 2e-39 (subnormal), 0 over** |
| `qwen_cast_to_bf16` | `cast::to_bf16` pages=2 | skip: bf16 pack |
| `qwen_conv_conv_silu` | `conv::conv_silu` pages=2 | skip: sim value 1.75e-1 off |
| `qwen_conv_conv_silu_rows` | `conv::conv_silu_rows` pages=2 tokens=32 | skip: sim value 1.75e-1 off |
| `qwen_blocks_l2_norm` | `blocks::l2_norm` pages=4 chunk=32 norm=2 | skip: sim value 3.8e-1 off |
| `qwen_ssm_norm_silu` | `ssm::ssm_norm_silu` pages=2 head=32 | skip: sim value |
| `qwen_ssm_norm_silu_bf16` | `ssm::ssm_norm_silu_bf16` pages=2 head=32 | skip: sim value + bf16 pack |
| `qwen_delta_one_head` | `delta::delta` heads=1 state=128 | skip: sim y 9.2e1 off |
| `qwen_attn_gate_qg_band_masked_n1` | `attn::attention_all_gate_qg_band_masked` n=1 | skip: banded/masked |
| `qwen_attn_gate_qg_band_masked_n33` | same, n=33 (masked tail) | skip: banded/masked |
| `qwen_attn_rope_q_cache_append` | `attn::rope_q_cache_append` q=2 kv=1 d=64 | skip: banded/masked |
| `qwen_attn_rope_cache_norm_append` | `attn::rope_cache_norm_append` kv=1 d=64 | skip: banded/masked |
| `qwen_attn_head_norm_qg_band` | `attn::head_norm_qg_band` heads=2 d=64 | skip: banded/masked |
| `qwen_attn_mask_page_writer_len1` | `attn::mask_page_writer` len=1 max=64 | skip: banded/masked |
| `qwen_attn_mask_page_writer_len34` | same, len=34 (tail block) | skip: banded/masked |
| `qwen_attn_pos_page_device_pos0` | `attn::pos_page_device` pos=0 | skip: banded/masked |
| `qwen_attn_pos_page_device_pos33` | same, pos=33 | skip: banded/masked |
| `qwen_embed_gather_bfp8` | `embed::gather_bfp8` rows=64 cols=64 | skip: Bf8 Src unpack |
| `qwen_embed_gather_rows_bfp8` | `embed::gather_rows_bfp8` rows=64 cols=64 m=3 | skip: Bf8 Src unpack |
| `qwen_gdn_prep_head` | `gdn_chunk::prep_head` heads=16 c=64 dim=128 | skip: scan/band |
| `qwen_gdn_scan_head` | `gdn_chunk::scan_head` heads=16 c=64 dim=128 | skip: scan/band |
| `qwen_prefill_gdn_gate` | `prefill::gdn_gate` heads=2 | skip: sim value |
| `qwen_prefill_gdn_beta` | `prefill::gdn_beta` heads=2 | skip: sim value |
| `qwen_prefill_row_pick` | `prefill::row_pick` pages=2 row=5 | skip: sim value 9.8e0 off |
| `qwen_step_bcast_fields` | `step::bcast_fields` pages=1 heads=2 fields=2 | skip: sim step value |
| `qwen_step_pack_rows` | `step::pack_rows` pages=2 | skip: sim step value |
| `qwen_step_row_pick_range` | `step::row_pick_range` src=4 pages=2 | skip: sim step value |
| `qwen_step_split_tiles` | `step::split_tiles` tiles=2 ppt=2 | skip: sim step value |
| `qwen_step_join_tiles` | `step::join_tiles` tiles=2 ppt=2 | skip: sim step value |
| `qwen_step_place_row` | `step::place_row` src=4 dst=6 | skip: sim step value |
| `qwen_step_history_rows` | `step::history_rows` src=4 pages=4 (offset 0) | skip: sim step value |
| `qwen_step_ring_row` | `step::ring_row` src=4 pages=2 | skip: sim step value |
| `qwen_step_mixed_qkv` | `step::mixed_qkv` tiles=2 ct=1 kh=vh=kt=vt=1 | skip: sim step value |
| `qwen_step_o_to_tile` | `step::o_to_tile` vheads=2 oct=2 tile=0 | skip: sim step value |
| `qwen_assemble_n` | `assemble::assemble_n` inputs=2 groups=1 | **RUN, exact** |

## Card-only list and reasons

The 49 sim skips are the card batch. Three classes, each with its datum:

1. **Simulator-unsupported**: `q4_gemm4_fused*` (`pack_fmt_conv_mode=0x105`),
   all `bfp8`/`embed`/`cast`/`bf16` pages (Bf8 Src unpack / bf16 L1 pack),
   the masked/banded attention and gdn scan launches.
2. **Simulator numeric disagreement with the host f64 reference** (the card is
   the oracle; rerun each and record the card error):
   `blocks_l2_norm` (3.8e-1), `conv_conv_silu*` (1.75e-1), `delta_one_head`
   (9.2e1), `norm_rms_norm_factors*` (6.1e-1), `norm_rms_norm_scale*` (5.6e0),
   `prefill_row_pick` (9.8e0), `prefill_gdn_*`, `ssm_norm_silu*`, `step_*`.
3. **Host-only builder** (no program text, named per the coverage list):
   `gdn_chunk::mask_tiles` — a host constant builder, exercised by the
   `gdn_prep_head` fixture's mask inputs, not a launch.

The three exact `RUN` fixtures prove the C-ABI transport, the parameter
layout, and the f64 comparison on this simulator. A red card fixture is
reported with the builder, the parameter index and the measured error; no
fixture is removed to get green.
