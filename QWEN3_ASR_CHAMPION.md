# nkilib champion for Qwen3-ASR (SDK 2.34)

This branch is the public **SDK 2.34** nkilib (`a5b409a`, "NKI Lib 2026-11-30", the nkilib bundled in nki 0.8.0) plus the Qwen3-ASR decode kernel improvements. They were first written and measured on the SDK 2.33 nkilib (branch `qwen3-asr/2.33-champion`, based on `726c501`) and are **ported to the SDK 2.34 nkilib** here. The branch is meant to run with the Qwen3-ASR vllm-neuron champion branch (`jimburtoft/vllm-neuron`).

| kernel | change | measured on trn2 (SDK 2.33 HW, before the port) |
|---|---|---|
| `attention_block_tkg` / `qkv_tkg` | At B·S == 1 the QKV weight is stationary and the output is d-major. That removes 8 serial Vector PSUM adds and 6 head transposes, and fuses Q\|K RMSNorm and a single RoPE. | kernel **−10.0 % (LNC2) / −12.3 % (LNC1)** at a 2048-hidden decoder shape |
| `attention_tkg` | Batched block-KV decode (trn2, bf16, d_head 128, s_active 1, ≥ 32 batches/core): **stitch** writes the active token's K/V once per DMA-batch group, not per sequence. **dt4** keeps the fast K `dma_transpose` gather at the 512 decode bucket (resized block_len 4) instead of falling back to the PE path. | kernel **−19 to −24 %** at bucket 1024, **−54 to −57 %** at bucket 512; output identical |
| `attention_tkg` (packed FP8 KV) | **fp8st**: the same group stitch for the packed FP8 KV layout. The active token goes into the packed pair's lane, once per group. It only acts when the KV cache is packed FP8. | **−24 to −39 %** vs stock packed FP8 (b32–64, buckets 512/1024); output bit-identical to it |
| `mlp_tkg` | At T == 1 with gate/up column tiling off, the down projection runs in column-tiling mode: 24 matmuls instead of 96 strided ones, plus one contiguous output store. | kernel **−6.1 to −7.5 % (LNC2)**, neutral at LNC1, output bit-identical |

## Switches

| variable | default | meaning |
|---|---|---|
| `NKILIB_CR17_VARIANT` | `dt4+stitch+fp8st` | `+`-joined batched-decode flags for `attention_tkg`, read at import. `stock` turns them all off. Supported: `stitch`, `dt4`, `fp8st`. |
| `NKILIB_CR17_ALLOW_EXPERIMENTAL` | unset | `1` allows the rejected A/B flags (`evict`, `kcap64`, `kcap128`, `ktpe`, `vbuf`, `vskip`, `fp8kc16`). Reproduction only. |
| `NKILIB_CR17_VBUF_N` | `4` | number of persistent V buffers for the experimental `vbuf` / `vskip` flags. |

`kskip` / `kvskip` are always refused. Unknown flags raise `ValueError`. The QKV d-major path and the mlp_tkg single-token down-projection mode have no switch; they are gated on shape (see the commit messages).

## SDK 2.34 port notes

- **Active-KV append.** SDK 2.34's `attention_tkg` added an active-KV append path. When the caller passes `use_pos_id` or an `active_mask` (and the config supports it), the active token gets its own s_prior tile instead of overwriting the last prior slot. All the batched-decode flags assume the overwrite, so `_cr17_gate` / `_cr17_gate_fp8` now also require `not append_active_kv`. On the append path the kernel runs SDK 2.34's code unchanged. With a pre-generated mask and no `active_mask`, which is how the Qwen3-ASR attention-block tests call it, the overwrite path is still used and the flags act. This was checked in the simulator at bs 32 / 64 / 408 (folded), block_len 4 / 8.
- **LoRA.** SDK 2.34 added multi-LoRA to `qkv_tkg`, `attention_block_tkg` and `mlp_tkg`. The d-major QKV path and the single-token down-projection mode are turned off when LoRA is in use.
- **Not yet re-measured on hardware.** The numbers above are from SDK 2.33 hardware. The port was checked with the NKI CPU simulator (nki 0.8.0, trn2 target) only. The simulator does not measure performance and does not check SBUF/PSUM capacity.

## Tests

- The new tests are `test_attn_blk_fast` (2 d-major configs), `test_mlp_tkg_single_token_down_column_tiling` (5 cases), `test/unit/nkilib/core/mlp/test_mlp_tkg_single_token_gate.py`, and `test_attention_block_tkg_qwen3_asr_fp8.py`. That last file has packed FP8 KV at the Qwen3-ASR decode shape (16 Q / 8 KV heads, d_head 128, H 2048, block 32, LNC1, bs 4/8/51, buckets 512/1024) plus a bf16 control.
- On SDK 2.33 hardware, stock and patched nkilib suites gave identical pass/fail.

## Qwen3-ASR results (SDK 2.33)

- **Single stream** (TP4, LNC2, 30 s audio): E2E p50 360 → 342 ms with the attention change. The mlp change saves another 9 ms.
- **Throughput** (TP1, 30 s, with `decode_context_length_buckets [512]` in vllm-neuron): **1,712–1,722 RTFx** at 8 replicas (LNC1) against 1,517–1,526 for stock nkilib, and **1,508–1,516** at 4 replicas (LNC2) against 1,366–1,383. Decode ITL at 51 running goes 44.0 → 34.6 ms. WER 6.01 %.
  - stitch alone at bucket 1024: +2.6 % / +3.4 %.
  - dt4 with the 512 bucket: a further +5.7 % / +8.4 %.
- **With FP8 KV** (`--kv-cache-dtype fp8_e4m3` + `fp8_packed_kv`): **1,784–1,792 RTFx** at TP1 × DP8 LNC1 MNS48, against 1,717–1,721 for bf16 KV. WER 6.07 %. KV capacity doubles (105k tokens per replica), but MNS 64/96 is not faster.
- **Rejected variants** of the batched-decode change. These stay behind `NKILIB_CR17_ALLOW_EXPERIMENTAL=1` for reproduction only:
  - `evict` (one PSUM eviction per 32 batches) gives **wrong results on hardware**, though it is bit-identical in the simulator.
  - `kcap64`/`kcap128` (coarser K gather) is 31–38 % slower.
  - `ktpe` (K via dma_copy + PE transpose) is 5–10 % slower.
  - `vbuf` and `vskip` (persistent V buffers, and oob skip on the V padding) range from neutral to −7 %, so they are not on by default.
  - `fp8kc16` (packed FP8 K gather cap of 16 rows) is correct but 7–32 % slower than `fp8st` alone.
- **`kskip`/`kvskip`** (oob skip on the K gather) **hang the trn2 device** and are refused.

## Use

nkilib ships inside the `nki` wheel as the top-level package `nkilib`. To use this branch, put `src/nkilib_src` first on `PYTHONPATH`. That shadows the bundled copy, so nothing needs to be reinstalled:

```bash
git clone -b qwen3-asr/2.34-champion https://github.com/jimburtoft/nki-library.git
export PYTHONPATH=$PWD/nki-library/src/nkilib_src:$PYTHONPATH
python -c "import nkilib; print(nkilib.__file__)"   # must point into nki-library/
```

**Use private NKI caches.** The NKI trace-cache key does not hash nkilib source, so a shared cache silently serves the stock kernels. Set a fresh `NKI_TRACE_CACHE_URL` and `NKI_COMPILE_CACHE_URL` (and `VLLM_CACHE_ROOT`) for each nkilib revision. The vllm-neuron champion's `qwen3_asr/setup_champion.sh` does all of this.

Requires the SDK 2.34 toolchain: nki 0.8.x and the matching neuronx-cc.
