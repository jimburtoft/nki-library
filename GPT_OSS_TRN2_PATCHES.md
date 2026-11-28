# GPT-OSS decode/prefill kernel patches for Trn2 (SDK 2.34 port)

This branch (`gptoss-trn2-perf-2.34`) is the NKI Library shipped in the SDK 2.34 pre-release vLLM image
(nki 0.8.0) plus the same changes as `gptoss-trn2-perf-2.33`, ported to the 2.34 code. It changes six
kernels (several changes in `bwmm_shard_on_I`) and fixes one correctness defect in every copy of the TKG down projection.
The changes make GPT-OSS (and other MoE models with a small per-rank intermediate size)
faster on Trn2. Each change is opt-in by shape or input layout. A caller that passes the
stock shapes and layouts gets the same results as the stock 2.34 nkilib.

Use it with the GPT-OSS model changes on the `gptoss-trn2-perf-0.29` branch of
<https://github.com/jimburtoft/vllm-neuron>. That model code checks for the
`SUPPORTS_GATE_UP_MAJOR` and `SWA_SINK_STATIC` markers below. With stock nkilib it keeps the
stock layout and the stock prefill MoE kernel.

## Changes

| Kernel | Change | Effect (GPT-OSS 20B, trn2.3xlarge, TP=4) |
|---|---|---|
| `core/moe/moe_tkg` gate/up projection | Pack all I tiles of a projection into one PSUM bank (gate in bank 0, up in bank 1, down from bank 2). Stock gives each 128-row I tile its own bank, so gate, up, and down compete for 8 banks and run one expert at a time. | Decode |
| `core/moe/moe_tkg` down projection | Down-weight DMA on hardware DGE, on the Scalar queue for T >= 8 | Decode |
| `core/moe/moe_tkg/mlp_tkg_constants.py` | In auto-alloc mode, the weight ring was fixed at 2 slots. Down now gets all its tiles and gate/up gets 2x the required tiles. | Decode |
| `core/moe/moe_tkg` selective/all-expert | Accept gate/up weights gate/up-major as `[E, 2, H, I]` (detected by `shape[1] == 2`). This gives 2.5x larger DMA packets than `[E, H, 2, I]`. Marker: `SUPPORTS_GATE_UP_MAJOR`. | Decode, BS >= 8 |
| `core/moe/moe_cte/bwmm_shard_on_I.py` | Per-expert weight DMAs on hardware DGE instead of software DGE on GpSimd, which is the busiest prefill engine | TTFT -5 to -8% |
| `core/moe/moe_cte/bwmm_shard_on_I.py` per-channel FP8 | FP8 weight tiles go straight into `nc_matmul` (FP8 x BF16, FP32 accumulation; scale applied at PSUM eviction) instead of being copied to BF16 first. The down-projection scale row is broadcast to all 128 partitions by one DMA (partition stride 0) instead of 4 Vector stream shuffles per tile. The per-channel scales of a block are loaded with one DMA (gate/up) and one DMA per 1024-wide H tile (down) instead of one per 128- or 512-wide tile. `NKILIB_FP8_DIRECT_MATMUL=0` / `NKILIB_DOWN_SCALE_DMA_BCAST=0` / `NKILIB_FP8_SCALE_COALESCE=0` restore the old paths. Markers: `FP8_DIRECT_MATMUL`, `DOWN_SCALE_DMA_BCAST`, `FP8_SCALE_COALESCE`. | FP8 prefill without the BF16 expert copy (`GPTOSS_HYBRID_PREFILL=0`): TTFT +32 % -> +5 % vs the BF16 copy |
| `core/moe/moe_cte/bwmm_shard_on_I.py` gate/up layout | Accept the gate/up weight gate/up-major as `[E, 2, H, I]` (detected by `shape[1] == 2`), the same layout `moe_tkg` reads. One FP8 tensor then serves prefill and decode. Marker: `bwmm_shard_on_I.SUPPORTS_GATE_UP_MAJOR`. | FP8 without the BF16 copy: decode as fast as with the copy |
| `core/moe/moe_cte/bwmm_shard_on_I.py` down bias | The [1, H] down-projection bias row is broadcast to all 128 partitions by one DMA (partition stride 0) instead of Vector stream shuffles, once per block. Applies to BF16 and FP8. `NKILIB_DOWN_BIAS_DMA_BCAST=0` restores the shuffles. Marker: `DOWN_BIAS_DMA_BCAST`. | Prefill MoE kernel -9 % (BF16 and FP8); with it, FP8 without the BF16 copy matches the BF16 copy |
| `core/output_projection/output_projection_tkg.py` | Bias as a PSUM-initializing ones-matmul when unquantized and B*S <= 32: no [B*S, H] bias broadcast tile and no add at eviction (ported from the GPT-OSS 120B Trn3 decode kernel). `NKILIB_OPROJ_BIAS_PSUM_INIT=0` restores the old path. Marker: `BIAS_PSUM_INIT`. Also an opt-in `NKILIB_OPROJ_WOUT_DMA_ENGINE` (off by default; not a win on Trn2). | decode -0.1 to -1.3 % (BS 1-64) |
| `core/attention/attention_segmented_cte.py` | Remove a dynamic loop in the sliding-window sink path that only re-copied `sink` into `sink_masked`. With a dynamic-loop MoE kernel in the same graph (for example `shard_on_i_hybrid`), neuronx-cc 2.27 failed with `NCC_IGCA024` for 6+ layers. Marker: `SWA_SINK_STATIC`. | Enables hybrid prefill MoE |
| `experimental/transformer/attention_block_tkg.py` | GQA V extraction: one strided DMA per KV head instead of one 128-byte DMA per (batch, head), at S_tkg == 1 only. S_tkg > 1 (speculative-decoding verify) keeps the per-(batch, head) copy, because the strided SBUF source does not lower there. | Decode, BS > 1 |
| `mlp_tkg_down_projection_lhs_rhs_swap.py` (all 7 copies) | **Correctness fix.** With FP8 row quantization, the PSUM-to-SBUF eviction sliced the dequant scale at `index * size` of the current PSUM tile. For a partial last tile that is the wrong column offset, so those H columns got another column's scale. The slice now uses the tile's `start_offset`/`end_offset`. Copies fixed: `core/mlp/mlp_tkg`, `core/moe/moe_tkg`, `experimental/kimi_k3/situ_moe_kernel`, and `models/gpt_oss/{c128,c512,c128spec}_giga_kernel` (moe_tkg) plus `models/gpt_oss/draft_giga_kernel` (mlp_tkg). The last two are new in 2.34 and have the same defect. | Wrong decode output at batch 33-64 without it (GPT-OSS FP8) |

All measurements below were taken on the 2.33 branch; the 2.34 port has not been re-measured on hardware yet.

Measured together with the vLLM 0.29 model branch (trn2.3xlarge, TP=4, FP8 experts), removing only
these kernel changes (and the hybrid prefill MoE kernel they enable) makes TTFT 1.5-1.6x slower and
decode 1.18-1.25x slower (1 to 32 concurrent requests). Greedy outputs are identical with and without them.

All changes are bit-identical to stock on the NKI CPU simulator for the shapes tested, and
token-identical on Trn2 hardware. The per-channel FP8 change is exact against a BF16-dequantized reference
in the simulator (the scales are powers of two); the down-bias change is bit-identical to the shuffles.

FP8 prefill without the BF16 copy, trn2 (4 cores, TP=4, same session), time to first token at 2,048 / 4,096 tokens:
FP8 + BF16 copy 127.1 / 249.6 ms; **FP8 only 126.9 / 249.2 ms** (equal); FP8 only before the down-bias change
135.3 / 264.2 ms; FP8 with the stock upcast 167.2 / 325.8 ms. Kernel level (`bwmm_shard_on_I`, H 3072, I 768,
E 8, top-4, 1024 tokens, cycles): stock BF16 1.462-1.465 G; this branch BF16 1.296-1.300 G (-11 %), FP8
1.359-1.364 G (-7 % vs stock BF16); the stock FP8 upcast is 2.10 G. Dropping the copy doubles the KV cache (1.01M vs 0.54M tokens at
`gpu_memory_utilization` 0.80). GSM8K-CoT (250 questions): 0.864 vs 0.868 with the copy.

## SDK 2.34 port notes

No patch was skipped as already present: stock 2.34 has none of these changes or fixes. Differences from the 2.33 branch:

- `moe_tkg` gate/up projection: 2.34 moved the PSUM eviction into `_copy_psums_to_output`, which now takes the packed
  PSUM bank as an optional `packed_psum` argument. 2.34 also adds a fused `[H, 2 * I]` gate/up load (Trn2, auto-alloc, `[E, H, 2, I]` layout only).
  Selective-expert passes no fused view for the gate/up-major layout, so that layout takes the split loads. The fused path's
  weight ring is capped at one slot per fused H tile (min 2), not the 2x ring the split path now uses, so the larger
  ring does not double SBUF use there.
- `moe_tkg` down projection: 2.34 chose the down-weight DGE mode with `_down_proj_dge_mode` (HWDGE only if `use_dge` or
  runtime-indexed on Trn2 auto-alloc). The port always uses HWDGE (Scalar queue for T >= 8), as on 2.33.
- `attention_segmented_cte`: the removed sink loop is identical in 2.34; `SWA_SINK_STATIC` sits after the new `logger`.
- `bwmm_shard_on_I`, `output_projection_tkg`, `attention_block_tkg`: merged at the same code locations. In
  `output_projection_tkg`, the 2.34 LoRA O-proj delta is still added after the eviction, so it composes with the PSUM bias init.
- The 2.33 branch's stray `bwmm_shard_on_I.py.orig` (added by 2 commits and later deleted) was never added here, so
  the commit that deleted it has no 2.34 counterpart.

Checked on CPU only (no hardware yet): every changed file parses. All patched modules import with the nki 0.7.0 CPU
package (no nki 0.8 CPU wheel was available), and the markers print `True`. The row-dequant fix was also checked in the
NKI simulator: all-expert `moe_tkg`, FP8 row scales, T=64, H 1536 (one full and one partial PSUM tile) matches a NumPy
reference (rel. error 4e-3). With the fix reverted, 511 of 1536 columns are wrong (rel. error 0.79).

## Install into the SDK 2.34 vLLM environment

```bash
# Activate the SDK 2.34 vLLM environment first.
pip install "git+https://github.com/jimburtoft/nki-library.git@gptoss-trn2-perf-2.34"
python -c "from nkilib.core.moe.moe_tkg import selective_expert_impl as m; print(m.SUPPORTS_GATE_UP_MAJOR)"   # prints True
python -c "from nkilib.core.moe.moe_cte import bwmm_shard_on_I as c; print(c.FP8_DIRECT_MATMUL, c.DOWN_SCALE_DMA_BCAST, c.FP8_SCALE_COALESCE, c.DOWN_BIAS_DMA_BCAST)"   # prints True True True True
# The vLLM-Neuron compile cache does not key on kernel source. Clear it after any kernel change:
rm -rf ~/.cache/neuron_libtorch
```

To go back to the bundled kernels, run `pip uninstall nki-library` (or set
`NKILIB_FORCE_BUNDLED_LIBRARY=true`) and clear the compile cache again.
