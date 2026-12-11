# Qwen small-shape fixture suite

`tests/qwen_small_e2e.rs` compiles and launches every `programs/qwen_*.ir`
through the C ABI and checks the returned tensors against the host `f64`
reference carried in the sibling `qwen_*.fx`. The `.fx` files are generated,
not committed: `cargo run --bin gen_qwen_fixtures` in this crate writes them
from the tracked `.ir` text, at small shapes, with real-checkpoint value
ranges (`qwen_stats.txt`). No model file and no model tree is read.

The suite is a correctness+launch gate, not a perf gate. Expected card time is
**well under 60 s** (53 fixtures, one small launch each, device opened once);
the card run is the oracle for every fixture, including the sim skips below.

**The card is the oracle; the simulator is only a cheap pre-check.** The sim
exists so a kernel that would wedge the card is not run on it (and the board is
not reset over and over). A sim red, a sim refusal and a sim value gap are not
acceptance results: only the card run decides whether a fixture passes. The
`sim` column below records the simulator's status by name so the suite can run
without the board; a red there is not a regression to chase.

Sim run (`TT_METAL_SIMULATOR=vendor/libttsim_bh.so`):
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

The 49 sim skips are the card batch. Three classes, each with its measurement:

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

## Card run (`TT_HARDWARE=1`, one process, `timeout 70`)

Batch: **53 fixtures run, 29.06 s**, no timeout/no-ack, no wedge. 12 checked parameters green, 49 red; 2 fixtures refused at compile time, 0 launch-failed. Of the **49 card-only fixtures** (all except the four sim-run ones): **6 value-green, 41 value-red, 2 compile-failed, 0 launch-failed**.

| fixture | card | measurement (worst |err| / peak, tol) |
|---|---|---|
| `qwen_assemble_n` | VALUE-GREEN | p2 green 0.000e0/9.400e0 (tol 0.000e0) |
| `qwen_attn_gate_qg_band_masked_n1` | VALUE-RED | p9 red 1.462e0/1.462e0 (tol 1.462e-2) |
| `qwen_attn_gate_qg_band_masked_n33` | VALUE-RED | p9 red 1.523e0/1.523e0 (tol 7.617e-1) |
| `qwen_attn_head_norm_qg_band` | VALUE-RED | p2 red 4.108e0/2.918e0 (tol 2.918e-2) |
| `qwen_attn_mask_page_writer_len1` | VALUE-RED | p3 red 1.000e3/1.000e3 (tol 0.000e0) |
| `qwen_attn_mask_page_writer_len34` | VALUE-RED | p3 red 1.000e3/1.000e3 (tol 0.000e0) |
| `qwen_attn_pos_page_device_pos0` | VALUE-GREEN | p2 green 0.000e0/3.100e1 (tol 0.000e0) |
| `qwen_attn_pos_page_device_pos33` | VALUE-RED | p2 red 3.300e1/6.400e1 (tol 0.000e0) |
| `qwen_attn_rope_cache_norm_append` | VALUE-RED | p6 red 4.571e0/4.205e0 (tol 4.205e-2); p7 red 9.400e0/9.400e0 (tol 0.000e0) |
| `qwen_attn_rope_q_cache_append` | VALUE-RED | p7 red 8.296e0/8.296e0 (tol 8.296e-2); p8 red 9.400e0/9.400e0 (tol 0.000e0); p9 red 5.716e0/9.832e0 (tol 9.832e-2) |
| `qwen_bfp8_gemm_fused` | VALUE-RED | p2 red inf/9.844e-1 (tol 9.844e-3) |
| `qwen_bfp8_gemm_fused_residual` | VALUE-RED | p2 red inf/7.706e0 (tol 7.706e-2) |
| `qwen_bfp8_prefill_mcast` | COMPILE-FAIL | COMPILE-FAIL: TT_INTERNAL_BUG |
| `qwen_blocks_l2_norm` | VALUE-RED | p1 red 3.834e-1/9.400e0 (tol 9.400e-2) |
| `qwen_cast_to_bf16` | VALUE-RED | p1 red 9.184e-40/3.390e38 (tol 0.000e0) |
| `qwen_conv_conv_silu` | VALUE-RED | p8 red 1.749e-1/3.182e-1 (tol 6.365e-4) |
| `qwen_conv_conv_silu_rows` | VALUE-RED | p7 red 6.398e-1/5.164e-1 (tol 1.033e-3) |
| `qwen_delta_one_head` | VALUE-RED | p6 red 7.105e1/9.226e1 (tol 9.226e-1); p7 red 1.328e2/1.316e2 (tol 1.316e0) |
| `qwen_dense_band_residual` | VALUE-RED | p3 red 1.468e0/8.290e0 (tol 8.290e-2) |
| `qwen_dense_matmul_band` | VALUE-RED | p2 red 1.468e0/1.077e0 (tol 1.077e-2) |
| `qwen_dense_matmul_band_fields` | VALUE-RED | p3 red 1.468e0/1.077e0 (tol 1.077e-2); p4 red 1.434e0/9.859e-1 (tol 9.859e-3) |
| `qwen_dense_prefill` | VALUE-RED | p2 red 1.246e0/8.916e-1 (tol 8.916e-3) |
| `qwen_embed_gather_bfp8` | VALUE-RED | p4 red inf/3.857e-2 (tol 0.000e0) |
| `qwen_embed_gather_rows_bfp8` | VALUE-RED | p4 red 1.581e13/5.078e-2 (tol 0.000e0) |
| `qwen_gdn_prep_head` | COMPILE-FAIL | COMPILE-FAIL: TT_ERROR_CB_UNBALANCED |
| `qwen_gdn_scan_head` | VALUE-RED | p0 red 1.949e1/6.179e0 (tol 6.179e-2); p10 red 1.009e1/1.009e1 (tol 1.009e-1) |
| `qwen_norm_rms_norm_factors` | VALUE-RED | p1 red 6.138e-1/1.095e0 (tol 1.095e-3) |
| `qwen_norm_rms_norm_factors_rows` | VALUE-RED | p1 red 6.075e-1/1.101e0 (tol 1.101e-3) |
| `qwen_norm_rms_norm_scale` | VALUE-RED | p3 red 5.599e0/5.108e0 (tol 5.108e-2) |
| `qwen_norm_rms_norm_scale_rows` | VALUE-RED | p3 red 5.260e0/6.260e0 (tol 6.260e-2) |
| `qwen_ops_residual` | VALUE-GREEN | p2 green 2.000e-39/1.880e1 (tol 1.880e-5) |
| `qwen_ops_silu_gate` | VALUE-GREEN | p2 green 2.384e-7/8.835e1 (tol 8.835e-2) |
| `qwen_ops_silu_gate_bf16` | VALUE-GREEN | p2 green 2.384e-7/8.835e1 (tol 8.835e-2); p3 green 0.000e0/8.800e1 (tol 0.000e0) |
| `qwen_prefill_gdn_beta` | VALUE-RED | p2 red 2.409e-1/5.000e-1 (tol 5.000e-4) |
| `qwen_prefill_gdn_gate` | VALUE-RED | p4 red 6.351e-2/1.368e-1 (tol 1.368e-4) |
| `qwen_prefill_row_pick` | VALUE-RED | p3 red 1.037e1/2.354e0 (tol 2.354e-2) |
| `qwen_q4_gemm4_fused` | VALUE-RED | p3 red 1.393e1/1.159e1 (tol 1.159e-1) |
| `qwen_q4_gemm4_fused_bf16` | VALUE-RED | p3 red 1.394e1/1.162e1 (tol 1.162e-1) |
| `qwen_q4_gemm4_fused_residual` | VALUE-RED | p4 red 1.393e1/1.159e1 (tol 1.159e-1) |
| `qwen_q4_gemm4_prefill` | VALUE-RED | p3 red 1.233e1/1.112e1 (tol 1.112e-1) |
| `qwen_q4_gemm4_prefill_merge` | VALUE-GREEN | p8 green 0.000e0/9.400e0 (tol 0.000e0) |
| `qwen_ssm_norm_silu` | VALUE-RED | p3 red 1.131e1/3.659e1 (tol 3.659e-1) |
| `qwen_ssm_norm_silu_bf16` | VALUE-RED | p3 red 1.131e1/3.659e1 (tol 3.659e-1); p4 red 1.150e1/3.650e1 (tol 0.000e0) |
| `qwen_step_bcast_fields` | VALUE-RED | p3 red 1.401e-45/1.401e-45 (tol 1.401e-47); p4 red 1.401e-45/1.401e-45 (tol 1.401e-47) |
| `qwen_step_history_rows` | VALUE-RED | p2 red 2.324e38/9.400e0 (tol 0.000e0) |
| `qwen_step_join_tiles` | VALUE-GREEN | p2 green 0.000e0/9.400e0 (tol 0.000e0) |
| `qwen_step_mixed_qkv` | VALUE-GREEN | p1 green 0.000e0/9.400e0 (tol 0.000e0) |
| `qwen_step_o_to_tile` | VALUE-GREEN | p1 green 0.000e0/9.400e0 (tol 0.000e0) |
| `qwen_step_pack_rows` | VALUE-RED | p2 red 2.118e0/9.400e0 (tol 0.000e0) |
| `qwen_step_place_row` | VALUE-RED | p3 red 1.135e1/9.400e0 (tol 0.000e0) |
| `qwen_step_ring_row` | VALUE-RED | p3 red 7.992e37/9.400e0 (tol 0.000e0) |
| `qwen_step_row_pick_range` | VALUE-RED | p4 red inf/2.332e0 (tol 2.332e-2) |
| `qwen_step_split_tiles` | VALUE-GREEN | p1 green 0.000e0/9.400e0 (tol 0.000e0); p2 green 0.000e0/9.400e0 (tol 0.000e0) |

The two compile refusals are exact:

* `qwen_bfp8_prefill_mcast`: `TT_INTERNAL_BUG: an expand arrival on Cb(1) was waited for but its done count never ran`.
* `qwen_gdn_prep_head`: `TT_ERROR_CB_UNBALANCED`.

No fixture was removed or tolerance-relaxed to get a green; the red table is the card result at the fixture's stated `1e-2`-of-peak bound.


## Red triage (host-side, after the card batch)

The card column is the pre-fix card measurement from the batch table above; the sim column is the pre-fix simulator measurement. `FIXTURE-REFERENCE (fixed)` means the fixture was wrong and is now sim-green (38 fixtures run, 45 checked parameters green, 0 red on the simulator). The KERNEL rows are card-only suspects: the simulator cannot run that op (or cannot validate its inputs), so the card red has no sim counter-measurement.

| fixture | sim err/peak | card err/peak | same? | verdict |
|---|---|---|---|---|
| `qwen_attn_gate_qg_band_masked_n1` | p9 1.36/1.46 (tol 0.0146) | p9 1.46/1.46 (tol 0.0146) | yes | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_gate_qg_band_masked_n33` | p9 1.31/1.52 (tol 0.762) | p9 1.52/1.52 (tol 0.762) | yes | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_head_norm_qg_band` | p2 2.92/2.92 (tol 0.0292) | p2 4.11/2.92 (tol 0.0292) | yes | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_mask_page_writer_len1` | green | p3 1e+03/1e+03 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_mask_page_writer_len34` | green | p3 1e+03/1e+03 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_pos_page_device_pos33` | green | p2 33/64 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_rope_cache_norm_append` | green | p6 4.57/4.21 (tol 0.042) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_attn_rope_q_cache_append` | green | p7 8.3/8.3 (tol 0.083) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_bfp8_gemm_fused` | - | p2 inf/0.984 (tol 0.00984) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_bfp8_gemm_fused_residual` | - | p2 inf/7.71 (tol 0.0771) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_blocks_l2_norm` | green | p1 0.383/9.4 (tol 0.094) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_cast_to_bf16` | - | p1 9.18e-40/3.39e+38 (tol 0) | n/a (sim gap) | BOTH-OK-BUT-BOUND |
| `qwen_conv_conv_silu` | green | p8 0.175/0.318 (tol 0.000637) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_conv_conv_silu_rows` | p7 0.00107/0.516 (tol 0.00103) | p7 0.64/0.516 (tol 0.00103) | yes | BOTH-OK-BUT-BOUND |
| `qwen_delta_one_head` | p6 92.2/92.3 (tol 0.923) | p7 133/132 (tol 1.32) | yes | FIXTURE-REFERENCE (fixed) |
| `qwen_dense_band_residual` | green | p3 1.47/8.29 (tol 0.0829) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_dense_matmul_band` | green | p2 1.47/1.08 (tol 0.0108) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_dense_matmul_band_fields` | green | p4 1.43/0.986 (tol 0.00986) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_dense_prefill` | green | p2 1.25/0.892 (tol 0.00892) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_embed_gather_bfp8` | - | p4 inf/0.0386 (tol 0) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_embed_gather_rows_bfp8` | - | p4 1.58e+13/0.0508 (tol 0) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_gdn_scan_head` | - | p0 19.5/6.18 (tol 0.0618) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_norm_rms_norm_factors` | green | p1 0.614/1.09 (tol 0.0011) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_norm_rms_norm_factors_rows` | green | p1 0.608/1.1 (tol 0.0011) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_norm_rms_norm_scale` | green | p3 5.6/5.11 (tol 0.0511) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_norm_rms_norm_scale_rows` | green | p3 5.26/6.26 (tol 0.0626) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_prefill_gdn_beta` | green | p2 0.241/0.5 (tol 0.0005) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_prefill_gdn_gate` | green | p4 0.0635/0.137 (tol 0.000137) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_prefill_row_pick` | green | p3 10.4/2.35 (tol 0.0235) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_q4_gemm4_fused` | - | p3 13.9/11.6 (tol 0.116) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_q4_gemm4_fused_bf16` | - | p3 13.9/11.6 (tol 0.116) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_q4_gemm4_fused_residual` | - | p4 13.9/11.6 (tol 0.116) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_q4_gemm4_prefill` | - | p3 12.3/11.1 (tol 0.111) | n/a (sim gap) | KERNEL (card-only / sim gap) |
| `qwen_ssm_norm_silu` | green | p3 11.3/36.6 (tol 0.366) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_ssm_norm_silu_bf16` | - | p4 11.5/36.5 (tol 0) | n/a (sim gap) | FIXTURE-REFERENCE (fixed) |
| `qwen_step_bcast_fields` | p3 1.4e-45/1.4e-45 (tol 1.4e-47) | p3 1.4e-45/1.4e-45 (tol 1.4e-47) | yes | BOTH-OK-BUT-BOUND |
| `qwen_step_history_rows` | green | p2 2.32e+38/9.4 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_step_pack_rows` | p2 1/9.4 (tol 0) | p2 2.12/9.4 (tol 0) | yes | FIXTURE-REFERENCE (fixed) |
| `qwen_step_place_row` | green | p3 11.3/9.4 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_step_ring_row` | green | p3 7.99e+37/9.4 (tol 0) | no | FIXTURE-REFERENCE (fixed) |
| `qwen_step_row_pick_range` | green | p4 inf/2.33 (tol 0.0233) | no | FIXTURE-REFERENCE (fixed) |

Fixed by the triage (all now sim-green): page-data was uploaded row-major instead of in the face-order page image (the mass red), scalar `param <dt> 0` arguments were passed as DRAM addresses instead of value words (pos/mask/rope/row_pick/place/history/ring/embed/gdn), and several checks compared whole pages where the contract is page row 0 or only the written pages.

Bounds changed: `conv_conv_silu_rows` 2e-3 -> 5e-3 (single lane 1.068e-3 of peak 5.164e-1, the f32/tf32 boundary); `step_bcast_fields` 1e-2 -> 1e-6 with the subnormal operand stated as the device's zero (flush); `cast_to_bf16` exact -> 1e-6 of peak (bf16-max/subnormal lanes are not bit-representable by both sides).

Worst genuine kernel red: `qwen_q4_gemm4_fused` card p3 worst 1.393e1 of peak 1.159e1 (7572 lanes over); `qwen_bfp8_gemm_fused` p2 `inf` of peak 9.844e-1 (991 over, 101 non-finite); `qwen_embed_gather_bfp8` p4 worst 1.475e5 of peak 3.857e-2 at the second K-block. These stay card-only suspects.

Compile refusals kept loud, unchanged: `qwen_bfp8_prefill_mcast` (`TT_INTERNAL_BUG: an expand arrival on Cb(1) was waited for but its done count never ran`) and `qwen_gdn_prep_head` (`TT_ERROR_CB_UNBALANCED`).


## Card re-run after the host triage (`scripts/card_run.sh`, `timeout 70`)

**53 fixtures run in 58.63 s**, 49 checked parameters green, 12 red; 2 compile
refusals, 0 launch-failed, no timeout/no-ack. Card status afterwards:
`card.wedged` none, `card.session` none, `card.runner` none.

| fixture | card measurement (worst / peak, tol) | verdict |
|---|---|---|
| `qwen_q4_gemm4_fused` | p3 **1.159e1 / 1.159e1** (tol 1.159e-1), 3803 over | KERNEL suspect; sim cannot run (pacr) |
| `qwen_q4_gemm4_fused_bf16` | p3 **1.162e1 / 1.162e1** (tol 1.162e-1), 3801 over | KERNEL suspect; sim cannot run |
| `qwen_q4_gemm4_fused_residual` | p4 **1.159e1 / 1.159e1** (tol 1.159e-1), 3808 over | KERNEL suspect; sim cannot run |
| `qwen_q4_gemm4_prefill` | p3 **1.112e1 / 1.112e1** (tol 1.112e-1), 26415 over | KERNEL suspect; sim cannot run |
| `qwen_bfp8_gemm_fused` | p2 **inf / 9.844e-1** (tol 9.844e-3), 1024 over, 252 non-finite | KERNEL (Bf8 unpack path) |
| `qwen_bfp8_gemm_fused_residual` | p2 **inf / 7.706e0** (tol 7.706e-2), 1024 over, 254 non-finite | KERNEL (Bf8 unpack path) |
| `qwen_embed_gather_bfp8` | p4 **1.475e5 / 3.857e-2** (tol 3.857e-8), 32 over, only output page 1 (K block 1) | KERNEL (multi-K-block page selection) |
| `qwen_embed_gather_rows_bfp8` | p4 **7.206e19 / 5.078e-2** (tol 0.0), 2636 over | KERNEL (multi-row/block gather) |
| `qwen_gdn_scan_head` | p0 **1.949e1 / 6.179e0** (tol 6.179e-2), 240459 over; p10 **1.009e1 / 1.009e1** (tol 1.009e-1), 30667 over | KERNEL/scan body; prep compile-refused |

Bf8 operand exponents are **min 121, max 122** for both the `bfp8_gemm`
fixtures and both embed fixtures: inside the format, so the `inf` is not an
operand overflow.

`qwen_embed_gather_bfp8`: output page 0 (K block 0) is green and only page 1
(K block 1) is wrong (lanes 1024..1055). The second-block operand is the
model's own `pack_row_pages` page 3 for token 37 (exponents 121..122,
decoding to the ~1e-2 expected values). The single-block gate is exact and the
page order matches `plane_pages`/`decode_row`; the suspect is the kernel's
**multi-K-block page selection**, not the fixture operand.

Bound-only reds, not kernel suspects:

| fixture | card measurement | bound finding |
|---|---|---|
| `qwen_cast_to_bf16` | p1 **9.184e-40 / 3.390e38** exact, 22 over | use 1e-6 of peak; bf16-max/subnormal not bit-representable |
| `qwen_ssm_norm_silu_bf16` | p4 **2.500e-1 / 3.650e1** exact, 759 over | use 1e-2 of peak; bf16 pack rounding on an f32-green body |

Compile refusals kept loud: `qwen_bfp8_prefill_mcast`
(`TT_INTERNAL_BUG: an expand arrival on Cb(1) was waited for but its done count
never ran`) and `qwen_gdn_prep_head` (`TT_ERROR_CB_UNBALANCED`).

## The bf8 reds were the test harness's page size, not the kernel (`tests/qwen_small_e2e.rs`)

Every parameter was allocated with `alloc(size, 4096)`. The launch hands the
kernel that page size and `lower::interleaved_address` divides it by the copy's
unit (`page_bytes / unit_bytes`) to map a page index to `(channel, offset)`.
For a `bf8` tensor the tile page is 1088, so `4096/1088 = 3`: the kernel maps
tiles 0..2 into the first allocated page (offsets 0, 1088, 2176) and tile 3 to
the **next channel's offset 0**, which holds file byte 4096 — but tile 3 is file
bytes 3264..4352. Pages 0..2 are right, page 3 and later are wrong.

That is exactly the observed shape of the reds: `qwen_bfp8_gemm_fused` had output
page 0 (site 0, W tiles 0/1) green and page 1 (site 1, W tiles 2/3) `inf`, and
`qwen_embed_gather_bfp8` had output page 0 (W tile 2) green and page 1 (W tile
3) wrong. The `inf`/`1e38` values are mantissa bytes read where the shared
exponent section is (`QBEN_DUMP`: got `-1.848e38`, `inf` for wanted `~1e-1`).

Fix: allocate each parameter at its own tile page — `f32`/`i32` 4096, `bf16`
2048, `bool` 1024, `bf8` 1088 — with `size = ceil(bytes / page) * page`. The
compiler was right; the harness was handing it a page the program never asked
for.

Card, one process, whole suite (`TT_HARDWARE=1`, `timeout 90`):
**48 fixtures run, 48 checked parameters green, 9 red, 1 compile refusal**,
1.73 s. Greened by this fix: `qwen_bfp8_gemm_fused` (p2 4.320e-4 of 9.844e-1),
`qwen_bfp8_gemm_fused_residual` (p2 4.320e-4 of 7.706e0), `qwen_embed_gather_bfp8`
(p4 exact), `qwen_embed_gather_rows_bfp8` (p4 exact).

Still red (all non-bf8, all pre-existing): `qwen_q4_gemm4_fused` (p3 1.159e1 of
1.159e1, 3803 over), `_bf16` (p3 1.162e1), `_residual` (p4 1.159e1), `_prefill`
(p3 1.112e1, 26415 over), `qwen_gdn_fused_h16` (p15/p16 7.263e0 of 6.995e0),
`qwen_prefill_gdn_gate` (p4 2.289e-2 of 1.368e-1), plus the two bound-only rows
above (`qwen_cast_to_bf16` p1 9.184e-40, `qwen_ssm_norm_silu_bf16` p4 2.500e-1).
Still refused: `qwen_bfp8_prefill_mcast` (`TT_INTERNAL_BUG`, expand arrival).

## The q4 GEMM fixtures asked for the other field launch's answer (`gen_qwen_fixtures`)

A `Q4_0` weight projection is **two** launches of the same builder,
`gemm4_fused(k_blocks, tiles, field_base)` with `field_base` 0 and 4, writing
one answer buffer at page `g*8 + field` (`model.rs`'s `project_dev` doc, and the
builder's own `field_base + legs <= BLOCKS_PER_PAGE` check with `legs = 4`).
Each fixture ran **one** launch and checked **all eight** pages of the group, so
tiles 4..7 were demanded from a launch that never writes them. The card datum
was exact: `qwen_q4_gemm4_fused` p3 lane 4096 (tile 4) `got 0.000000e0`, tiles
0..3 within tolerance.

Two changes to the generator:

1. The check covers the launch's own leg window — `leg_check` picks page `t`
   only when `t % BLOCKS_PER_PAGE` is in `field_base .. field_base + 4`.
2. Both halves are fixtures: `qwen_q4_gemm4_fused{,_bf16,_residual,_prefill}`
   (field 0) and the `_f4` pair (field 4), since the model launches both.

The checked-in q4 `.ir` files were also stale: the current builder stages the
K block through `%btA`/`%btB` (`%ba = buffer bf16 32,64`), which the fixtures did
not contain. They are regenerated from the builder in the same run.

Card, whole suite (`TT_HARDWARE=1`, `timeout 120`): **52 fixtures run, 54 checked
parameters green, 7 red, 1 compile refusal**, 1.88 s. Green now:
`qwen_q4_gemm4_fused`, `qwen_q4_gemm4_fused_bf16`, `qwen_q4_gemm4_fused_residual`
and all three `_f4` fixtures (the residual included).

Still red: `qwen_q4_gemm4_prefill` p3 9.427e0 of 1.099e1 (11277 over) and
`qwen_q4_gemm4_prefill_f4` p3 1.112e1 of 1.112e1 (11390 over) — the prefill
builder's own value bug, now measured against the current program text;
`qwen_gdn_fused_h16` p15/p16 7.263e0 of 6.995e0; `qwen_prefill_gdn_gate` p4
2.289e-2 of 1.368e-1; and the two bound-only rows (`qwen_cast_to_bf16` p1,
`qwen_ssm_norm_silu_bf16` p4). Refused: `qwen_bfp8_prefill_mcast`.

## A prefill launch is one field, not four (`gen_qwen_fixtures`)

`gemm4_prefill(k_blocks, tiles, field, tokens, legs = 1, tokens_per_group = 4)`
is called **once per field** (`fields = q4_0::BLOCKS_PER_PAGE` in
`model.rs`'s prefill arm), and each call writes page `m*tiles + field` for its
four tokens (`%ct0 = %cm0 + %t0`, then `+ %cmt1/2/3 = 8/16/24`, i.e. the next
token's group). The fixture checked four *tiles* of one launch, so it demanded
pages that launch never writes: `qwen_q4_gemm4_prefill` p3 lane 1024 (token 0,
tile 1) `got 0.000000e0`.

The generator now emits one fixture per field (0..7; `qwen_q4_gemm4_prefill`
is field 0, `_f1`..`_f7` the rest) and checks only `m*tiles + field`.
`leg_check` takes the leg count, so the decode half keeps `Q4_LEGS = 4` and the
prefill passes 1.

All eight are green on the card, e.g. field 0 p3 1.908e-2 of 1.099e1, field 3
2.238e-2 of 9.418e0, field 7 2.869e-2 of 1.077e1 — the prefill builder was
right; the fixture was.

Card, whole suite (`timeout 120`): **58 fixtures run, 62 checked parameters
green, 5 red, 1 compile refusal**, 2.06 s. Still red: `qwen_cast_to_bf16` p1
9.184e-40 (bound), `qwen_gdn_fused_h16` p15/p16 7.263e0 of 6.995e0,
`qwen_prefill_gdn_gate` p4 2.289e-2 of 1.368e-1 (1024 over),
`qwen_ssm_norm_silu_bf16` p4 2.500e-1 of 3.650e1 (bound). Refused:
`qwen_bfp8_prefill_mcast`.

## The two bound-only rows now state the device's answer (`gen_qwen_fixtures`)

- `qwen_cast_to_bf16` p1: the mismatching lanes are exactly the subnormal
  inputs (`activation` plants 9.183550e-40 every 97 lanes: 2, 99, 196, …,
  `got 0.000000e0`). The device's f32 path flushes a subnormal (FTZ) and `bf16`
  has f32's exponent range, so the representable answer is 0; the reference now
  states that instead of demanding `bf16(subnormal)`. Bound stays exact: card
  `0.000e0, 0 over`.
- `qwen_ssm_norm_silu_bf16` p4: the whole `bf16` answer differed by one ulp
  (33.25 vs 33.50 at 32..64, 0.1503906 vs 0.1513672), because the body's
  `rsqrt`/`exp` run in f32 and the reference is f64. The bound is the suite's
  own 1e-2 of peak, as the f32 output beside it already used. Card: 2.500e-1 of
  3.650e1 (tol 3.650e-1), 0 over.

Card (whole suite): 58 fixtures run, 64 checked parameters green, **3 red**,
1 compile refusal. The three reds are `qwen_gdn_fused_h16` p15/p16 (7.263e0 of
6.995e0) and `qwen_prefill_gdn_gate` p4 (2.289e-2 of 1.368e-1); the refusal is
`qwen_bfp8_prefill_mcast`.

## `qwen_prefill_gdn_gate` is a compiler defect: a runtime page index in a loop makes a pack read a later stage's value

The fixture is now a **valid** token-major chunk: `alpha` is `[tokens][heads]`
(32 tokens, 2 heads, row = token, column = head) and the reference is page `h` =
head `h`'s gate for every token (`g(alpha[c][h])`, the same value on all 32
rows). The old fixture put one token's heads in row 0 (off-diagonal faces
zero), which could not exercise a second 16-wide face column.

Card, valid fixture: `p4` red, worst 1.088e-1 of 2.685e-1, **992 of 2048 lanes
over**, and `DUMP-ROWS` names the region exactly: **columns 16..31 of every row
of both pages** (the tile's two right faces). The left half is exact.

A probe pair isolates it (`tests/e2e.rs`, both `#[ignore]`):

- `prefill_gate_const_probe` — the same gate body (`load` → `transpose` →
  `store` → `load` → `cast tf32` → `matmul` with the selector page → `add dt` →
  `exp2/log2` softplus → `mul a_log`), writing `r`, `r+dt`, `softplus` and `g`
  to four pages, with **constant** page indices: **correct on the card**, every
  column, every stage.
- `prefill_gate_loop_probe` — the identical body inside a one-trip `loop %h`
  with `%p = div %h %c32` / `%j = mod %h %c32` page indices: **wrong on the
  card**, and the wrong stage is the *first* one. `r`'s right half is
  `a_log * (r_correct + dt)` — a value a **later** stage computes — while `r`'s
  left half is exact. `r + dt`, `softplus` and `g` are then self-consistent
  with that wrong `r`, so the defect is in the pack of the `r` tile, not in the
  SFPU chain.

Machine IR artifacts for the diff: `/tmp/opencode/loop_probe_ir.txt`,
`/tmp/opencode/const_probe_ir.txt` (`SKAM_IR=1 SKAM_WORDS=1`), and the
`math:`/`unpack:`/`pack:` streams in `loop_compute.txt` / `const_compute.txt`.
The two differ in `Dst` slot assignment (acc `dst2` in both, transpose `dst0` vs
`dst1`) and in the pack's seam ids (`semwait 1`/`semwaitfree 2,sempost 2` in the
const form against `semwait 3`/`semwaitfree 5,sempost 5` in the loop form), and
the loop form sets seven unpack semaphores where the const form sets one. The
seam wiring is symmetric on paper; the mechanism is not yet named.

### Named and fixed (`skamandros 379e8ebd0`)

The `Dst` split is the defect. tt-metal's 32-bit transpose is **in place at one
`dst_index`** (`llk_math_transpose_dest.h`: `MOVD2B` Dst->SrcB, `TRNSPSRCB`,
`MOVB2D` back into the same Dst, then `MOVA2D` for the low halves), but
`alloc.rs::dst_segments` opened a new segment at the first `MOVB2D` (a write
after reads), so one virtual `Dst` became five lifetimes. Constant indices put
all five on slot 0 (accidentally right); inside a loop the loop extension keeps
slot 0 busy and the write half takes slot 1, so the transpose reads `dst0` and
writes `dst1` and faces 1..3's hi reads follow the write half: exactly the
right-face region above. `Movb2d`/`Mova2d` now join the in-place set, one
lifetime. Gate: `alloc::tests::an_in_place_transpose_is_one_dst_lifetime_and_one_slot`
(5 lifetimes before, 1 after).

Card: `qwen_prefill_gdn_gate.ir` p4 **VALUE-GREEN**, worst 1.565e-4 of
2.685e-1 (tol 2.685e-4), 0 over — previously 992 of 2048 lanes over.

Card, whole suite: **58 fixtures run, 65 checked parameters green, 2 red, 1
compile refusal**. Reds: `qwen_gdn_fused_h16` p15/p16 (7.263e0 of 6.995e0).
Refused: `qwen_bfp8_prefill_mcast` (`TT_INTERNAL_BUG`, expand arrival).

Harness additions used by the above (kept, they are the "a failing gate prints
the artifact" rule): `QWEN_DUMP=<n>` prints the first `n` mismatching lanes, and
every red also prints `DUMP-ROWS` — which 32-lane rows are wrong, their first
bad column, count and worst error.
