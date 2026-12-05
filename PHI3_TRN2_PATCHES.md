# Phi-3 family on Trainium2: NKI Library patches (on tag 2.34)

One change on top of NKI Library 2.34.

## `core/qkv/qkv_cte.py`: SBUF budget for the packed FP8 KV write

Prefill QKV with a packed FP8 KV cache (`fp8_packed=True`, `use_block_kv=True`) writes K and V into the cache from
inside the kernel. That write needs scratch per sequence tile (a scaled K copy, a paired transpose buffer, packed
rows, the clamped V and five index / scale columns) that the kernel's SBUF plan did not count. The weight buffers
took the space, and at Phi-4 shapes on Trainium2 (H 5120, TP 4, five KV heads per rank) compilation failed with
`NCC_IBIR229 State buffer allocation failed`.

The fix adds that scratch to the non-buffered tile space and, on this path only, keeps one weight buffer in reserve
when the plan is within one buffer of the limit (weight buffers are prefetch depth only, so this costs no
correctness). Other paths are unchanged.

Validated with Phi-4 (14B) on a trn2.3xlarge, TP 4, packed FP8 KV cache: GSM8K-400 97.0 %, needle retrieval to 15k
tokens. See https://github.com/jimburtoft/NeuronStuff/tree/main/phi4-vllm-neuron.
