---
license: apache-2.0
tags:
  - kernels
---

# finegrained-kernels

Triton GEMM + MoE kernels for fine-grained quantization — block/tensor/row-wise FP8, MXFP8, MXFP4,
two-level NVFP4, and INT2/INT4/INT8 weights, with fused gate|up GLU epilogues, fused intermediate requantization, and
expert routing — developed as part of the HuggingFace Transformers FP8 + MoE optimization effort.

All tuning and validation is on NVIDIA Blackwell (SM100 / B200), whose tcgen05 scaled-MMA the MX
paths target; Hopper (SM90) runs the same Triton paths, and ROCm / XPU backends are built but
unvalidated.

## Benchmarks

![MoE bench: finegrained-kernels vs references on B200](https://huggingface.co/datasets/IlyasMoutawwakil/benchmarks/resolve/main/finegrained-kernels/cold-weight-timing/bench_moe.png)

Real model shapes on an NVIDIA B200, against `transformers@main` (its `finegrained-fp8` hub kernel
integration), DeepGEMM, vLLM (`fused_moe`, CUTLASS, Marlin, ExLlama, humming), FlashInfer (TRT-LLM
routed MoE, CUTLASS MoE, dense FP4/MXFP8 GEMMs, SVDQuant), FBGEMM, transformers
`grouped_mm`/`batched_mm`, SonicMoE, OpenAI `triton_kernels`, megablocks, nvfp4-gemm and
`torch.nn.functional.scaled_(grouped_)mm`.
Decode is cudagraph-captured, prefill eager; a red ✕ marks a configuration that raised. Every
baseline's output is parity-checked against the finegrained-kernels anchor in the same run. See
[`bench/README.md`](bench/README.md) to reproduce.

## Public API

Three GEMM dispatchers, the two fused MoE forwards, and the load-time helpers:

```python
from finegrained_kernels import (
    matmul_2d, matmul_batched, matmul_grouped,           # GEMM dispatchers
    moe_fused_batched, moe_fused_grouped,                # fused MoE forwards
    swizzle_mx_scales, unswizzle_mx_scales,              # weight scales <-> tcgen05 layout, at load
    mxfp8_act_quant, mxfp4_act_quant, nvfp4_act_quant,   # row-wise group quantizers (weights at load, activations offline)
    get_supported_act_fns,                               # GLU activations the fused epilogue implements
)
```

The unfused two-GEMM references (`moe.moe_unfused_*`), the cuBLAS baseline (`moe.moe_torch_grouped`),
`scheduling.compute_grouped_scheduling` and the block/tensor fp8 and two-level NVFP4 quantizers stay
importable from their modules.

### GEMM dispatchers

Every op takes the same operand spec and routes to the right kernel **from the weight dtype and
scale shape** — the format falls out of the data, so it can never disagree with a parameter:

```python
matmul_2d(A, B, As=None, Bs=None, *, activation_format=None, gate=False, act_fn="silu",
          swiglu_alpha=None, swiglu_limit=None, quantize_output=False, output_dtype=None,
          a_global_scale=None, b_global_scale=None, output_global_scale=None)
matmul_batched(A, B, As, Bs, *, expert_ids, scatter_idx=None, ...same keywords...)
matmul_grouped(A, B, As, Bs, *, expert_start, gather_idx=None, scatter_idx=None, ...same keywords...)
```

- `A` `(M, K)` activations — raw bf16/fp16/fp32 (the op quantizes inline or offline as the format
  needs) or pre-quantized with `As`.
- `B` weights — `(N, K)` for `matmul_2d`, `(E, N, K)` for the routed ops. `Bs` selects the format
  (see the format matrix below).
- `activation_format` is the activations' quantization, in the same vocabulary as transformers'
  `FineGrainedConfig`: `None` (default) = the weights' own format, `"bf16"` = weight-only (W4A16 /
  W8A16), or an explicit `"fp8"` / `"int8"` / `"mxfp8"` / `"mxfp4"` / `"nvfp4"` (`"mxfp8"` on MXFP4 weights =
  the W4A8 chain). The weight format is never named — it is read off `B`/`Bs`.
- `gate=True, act_fn="silu", swiglu_alpha=..., swiglu_limit=...` fuses the gate|up GLU: `B` holds
  the interleaved `(2N, K)` gate|up rows (see the layout contract below) and the op returns the
  activated `(M, N)` intermediate; `quantize_output=True` stores it in `activation_format` for the
  next op (a `(C, Cs)` tuple is returned instead of a dense tensor). `act_fn=None` skips the
  activation and returns the raw `(M, 2N)` interleaved gate|up output, for an activation applied
  by the caller.
- `a_global_scale` / `b_global_scale` / `output_global_scale` are the NVFP4 second level, fp32
  globals folded onto the accumulator: one value for the tensor, or `(E,)` per expert. A
  per-expert `a_global_scale` needs rows that belong to one expert each: `matmul_batched` reads
  the row's expert id, and `matmul_grouped` requires expert-sorted rows (`gather_idx=None`). A
  gate|up stack whose halves a checkpoint calibrated separately carries one global per half; the
  loader merges those into one per expert (the up half's folds into the down projection's global,
  SwiGLU being linear in it) rather than the ops taking a second layout.
- Weight-only FP8 (`activation_format="bf16"`) also accepts coarse block scales and one scale
  per tensor/expert, with unquantized activations. Coarse FP8 entrypoints are inference-only.
- Routing: `matmul_batched` reads one expert id per row (`expert_ids`, EP sentinels
  `>= num_experts` skipped). Its `A` holds either one row per routed row or one row per token, as
  the gate|up reads the unexpanded hidden: routed row `s` reads row `s // top_k`, with
  `top_k = len(expert_ids) // len(A)`. `matmul_grouped` takes the launch maps from
  `compute_grouped_scheduling(expert_ids, num_experts, top_k)` — no pre-sorted input required.

### Weight format matrix

| format | `B` dtype | `Bs` | second level |
| --- | --- | --- | --- |
| full precision | bf16 / fp16 | `None` | — |
| block FP8 (128×128) | `float8_e4m3fn` | fp32 or UE8M0 `(⌈N/128⌉, K/128)` (the block is derived from the K dim, so K must divide) | — |
| tensor FP8 | `float8_e4m3fn` | one scalar | — |
| row-wise FP8 | `float8_e4m3fn` | fp32 `(N, 1)`, one per output row | — |
| MXFP8 | `float8_e4m3fn` | UE8M0 `(N, K/32)` (raw `uint8` accepted) | — |
| MXFP4 | packed E2M1 (`int8`, 2/byte) | UE8M0 `(N, K/32)` | — |
| NVFP4 | packed E2M1 (`int8`, 2/byte) | E4M3 `(N, K/16)` | fp32 global(s) |
| INT2 / INT4 / INT8 | interleaved `uint32` words (`32 / bits` values/word) | bf16 / fp16 / fp32 `(N, K/group)` | — |

Integer weights run weight-only on raw bf16/fp16 activations unless a ModelOpt recipe below quantizes the
activations. Per checkpoint recipe:

| Checkpoint recipe | Weight helper | `activation_format` | `As` | `b_global_scale` |
| --- | --- | --- | --- | --- |
| naturally packed integer words | `interleave_int_words` | raw (`None`) | — | — |
| GPTQ v1 / v2, including act-order | `repack_gptq_int4` (also returns `b_perm` when K is reordered) | raw | — | — |
| AWQ GEMM | `repack_awq_int4` | raw | — | — |
| ModelOpt INT4 (signed, `uint8` `(N/2, K)`, two output channels per byte) | `repack_modelopt_int4` | raw | — | — |
| ModelOpt INT8 (signed `int8` `(N, K)`, one scale per output channel) | `repack_modelopt_int8` | raw | — | — |
| ModelOpt `W4A8_AWQ` (symmetric INT4, original group scales) | `repack_modelopt_int4` | `"fp8"` | `input_scale` | `weight_scale_2` |
| ModelOpt INT8 SmoothQuant (symmetric per-channel INT8) | `repack_modelopt_int8` | `"int8"` | `input_scale` | — |
| ModelOpt `W4A8_MXFP4_FP8` (group-32 FP4) | — | `"fp8"` | `input_scale` | — |
| ModelOpt `W4A8_NVFP4_FP8` (group-32 FP4, E4M3 block scales) | — | `"fp8"` | `input_scale` | `weight_scale_2` |
| ModelOpt `NVFP4_SVD` (SVDQuant, dense only) | — | NVFP4 (default) | — (`a_global_scale=input_scale`) | `weight_scale_2` |
| GGML `Q4_0` / `Q8_0` | `repack_ggml_int` | raw | — | — |

Integer weights:

- `b_zero` (optional) is shaped like `Bs`; the default zero point is `2 ** (bits - 1)`.
- Dequantization rounds `(q - zero) * scale` in the scale dtype, then casts each weight to the activation
  dtype before multiplication, including per-channel scales (`group=K`, one scale per output row).
- Group widths and K tiles must divide one another; K must contain whole groups.
- Natural `int32` checkpoint words are rejected, so the two word layouts cannot be confused.
- The ModelOpt repacks also accept expert stacks and return `(weight, scale, None)`.
- `repack_ggml_int(payload, "Q4_0" | "Q8_0")` reads canonical little-endian `uint8` GGML blocks
  `(..., N, K/32, 18 | 34)` and returns FP32 group scales. Q8_0 is also a ModelOpt GGML recipe; Q4_0 follows
  upstream GGML. A GGUF loader supplies the payload and its logical shape (no container parsing). IQ codebooks,
  Q4_1 affine minima and Q5 formats are unsupported.
- Fused integer MoE blocks require matching widths, group recipes and zero-point presence across gate/up and
  down. Both projections may use per-channel scales despite their different K; scale dtypes and calibrated
  values may differ between projections.

AWQ `pre_quant_scale`:

- Pass it as `a_pre_quant_scale` to an integer GEMM, or fuse it upstream. It multiplies the raw input columns
  before any act-order permutation, rounded in the activation dtype.
- Dense scales are contiguous `(K,)`; routed scales are shared `(K,)` / `(1, K)` or per expert `(E, K)`, on the
  activation's device and in its dtype.
- MoE forwards accept `gate_up_proj_pre_quant_scale` and `down_proj_pre_quant_scale`, the down's optionally per
  expert. A fused gate/up stack uses one input transform for both halves, as after ModelOpt's resmoothing.
- It also applies on the MX/FP4 activation-quantized paths, including NVFP4 AWQ.

ModelOpt activation-quantized recipes:

- `W4A8_AWQ` reconstructs the weight, rounds it to E4M3 against `weight_scale_2`, and restores both calibrated
  factors before the FP32 bias/GLU.
- INT8 SmoothQuant accumulates the dot in INT32, then applies the per-channel weight scales and the input scale
  in FP32.
- Both take raw activations and keep the intermediate unquantized between projections; the down's own
  calibration and optional input transform apply before its quantization.
- `W4A8_MXFP4_FP8` / `W4A8_NVFP4_FP8` differ from group-16 NVFP4 W4A4 (NVFP4 here: E4M3 block scales plus a
  separate `weight_scale_2`). The FP8 activations keep one calibrated scale per tensor/expert, not re-quantized
  per block as MXFP8. The MX loops consume unit activation group scales; affine NVFP4 prefill reuses the
  weight-upcast GEMM, storing FP8-rounded inputs exactly in BF16. Both restore calibration in the FP32 epilogue.

ModelOpt `NVFP4_SVD` (SVDQuant) runs on dense `matmul_2d` with the BF16 `svdquant_lora_a` `(rank, K)`,
`svdquant_lora_b` `(N, rank)` and input `pre_quant_scale`:

```python
out = matmul_2d(
    x, weight.view(torch.int8), Bs=weight_scale,
    a_global_scale=input_scale, b_global_scale=weight_scale_2,
    a_pre_quant_scale=pre_quant_scale,
    svdquant_lora_a=lora_a, svdquant_lora_b=lora_b,
    simulate_unfused=True,
)
```

- Smoothing, NVFP4 activation quantization and the BF16 low-rank down projection normally share one pass;
  large rank-32 prefill on SM10x quantizes separately from the down projection. Both smooth the input without
  an extra activation buffer.
- The up projection is fused into the GEMM epilogue before GLU/requant. All dot products accumulate in FP32.
- `simulate_unfused=True` matches the BF16 materialization points of ModelOpt's two linear branches and their
  addition; the default keeps FP32 for the final sum.
- Factors use the checkpoint's orientation, without pre-folding smoothing or global scales into them. Weight
  scales may be affine or pre-swizzled at load time.
- Gate/up weights and their up-factor rows use the usual interleaved order; independent gate/up down factors
  can be concatenated with matching zero-padded up factors. Fused gate/up also requires shared smoothing and
  global scales.
- Supported: dense BF16 inference, ranks divisible by 32, K divisible by 64. Not implemented: routed SVDQuant
  MoE and Nunchaku's INT4/packed checkpoint layouts.
- `python bench/bench_moe.py SVDQuant` compares the complete linear on Gemma-4-31B up/down shapes against
  FlashInfer, including smoothing, activation quantization and the correction projections.

### Gate|up layout contract

A fused gate|up weight must already be in the layout the kernels read; preparing it is the
loader's job (transformers does it with its conversion ops):

- Rows are **interleaved**, `[gate_0, up_0, gate_1, up_1, ...]`. A stacked `[gate; up]` weight is
  not supported and returns wrong results without an error.
- With 128×128 block FP8, **no scale block may mix gate and up rows**: each projection keeps its
  own scale grid, and the scale rows are interleaved like the weight rows (`[gate block 0, up
  block 0, gate block 1, ...]`). Separate `gate_proj` / `up_proj` checkpoint tensors satisfy this,
  and so does a stacked `[gate; up]` matrix quantized as one when `N` is a multiple of 128 (block
  quantization is local, so the values match). A checkpoint quantized *after* interleaving, or a
  stacked one with `N` not a multiple of 128, has blocks that mix both. Moving rows cannot fix that
  (a 128-row block of one projection would need two scales), so the loader has to requantize those
  blocks; with power-of-two (UE8M0) scales that rescale is exact unless a value leaves the E4M3
  range.
- Per-row scales (MXFP8, MXFP4, NVFP4) and tensor-wide scales have no such ordering question.
  The NVFP4 per-expert globals of gate and up are merged into one per expert, as described above.

Routed ops carry the expert dim in front (`(E, ...)` weights and scales). MX scales may instead be
passed **pre-swizzled** — the 5D output of `swizzle_mx_scales` — which is the deployment contract:

```python
Bs5d = swizzle_mx_scales(Bs)                 # (N, K/g) or (E, N, K/g) -> the tcgen05 layout
gate_up_s = swizzle_mx_scales(gate_up_s, gate=True)   # stacked (E, 2I, H/g) gate|up slabs
```

Swizzle once at model load; the ops read the SWIZZLE_32_4_4 descriptor fast path directly (plain
row-major scales work everywhere but gather per group, capping the scaled dot below peak). A
pre-swizzled gate_up scale is ONE artifact — gate-interleaved (``gate=True``), returned 6-D so the
shape carries the layout — and every path consumes it directly: the fused kernels read a tile's
gate + up block pair off the descriptor, and a plain (unfused) GEMM remaps its block index
in-kernel. No de-interleaving, no per-path copies. One exception: the weight-only ops
(`activation_format="bf16"`, W4A16/W8A16) read affine scales only — keep the row-major scale around if that
path must run.

### MoE forwards

```python
out = moe_fused_grouped(          # prefill; moe_fused_batched is the decode sibling
    hidden_states,                # (T, H)
    top_k_index, top_k_weights,   # (T, K) routing (EP sentinels >= num_experts skipped)
    gate_up_proj,                 # (E, 2I, H)
    down_proj,                    # (E, H, I)
    gate_up_proj_scale_inv, down_proj_scale_inv,
    gate_up_proj_weight_global_scale=None,    # NVFP4 weight second level, per expert
    down_proj_weight_global_scale=None,
    gate_up_proj_input_global_scale=None,     # the checkpoint's calibrated activation input_scale
    down_proj_input_global_scale=None,
    act_fn="silu", swiglu_alpha=None, swiglu_limit=None,
    post_expert_norm=None,        # per-expert output norm: a get_supported_norms() name, or a callable
    post_expert_norm_weight=None, post_expert_norm_eps=1e-6,
    activation_format=None,       # activation quant for the whole block; None = the weights' format, "bf16" = bf16 acts
)
```

The fused forwards run gate_up + GLU + intermediate requant + down + routing-weighted top-k reduce
in two GEMM launches; `moe_unfused_*` are the two-GEMM + host-GLU references (bit-comparable via
`simulate_unfused=True`), and `moe_torch_grouped` is the `torch.scaled_grouped_mm` (cuBLAS)
baseline. `activation_format=None` follows the weight format; `"mxfp8"` on MXFP4 weights gives the
W4A8 chain; `"bf16"` keeps activations bf16 (weight-only W4A16/W8A16). For calibrated NVFP4 checkpoints the
per-projection `input_scale` rides as `*_input_global_scale`: the gate_up quantizes hidden against
its own, requants the intermediate against the down's, and the down consumes it — leave them `None`
for dynamic quant. The gate_up's is one value (its rows are the hidden states, quantized once
before routing); the down's may be per expert, since its rows are.

`post_expert_norm` covers models that norm the down output before the routing weights. It runs on
the routed rows — one row per expert application, where such a norm is defined. A
`get_supported_norms()` name (`"rms_norm"`, `"centered_rms_norm"` scaling by `1 + weight`, or
`"input_scaled_rms_norm"` scaling before normalizing) plus `post_expert_norm_weight` is FUSED: one
pass computes each row's `rsqrt` and the reduce the chain already runs applies it with the column
factor, so the normalized rows are never materialized. Anything else is a host callable applied to
the rows. `rms_norm_rows` exposes the standalone kernel.

### Load-time quantization helpers

`nvfp4_quantize_two_level(weight)` returns `(packed_e2m1, e4m3_block_scales, fp32_global)` — the
canonical two-level NVFP4 weight quant (`global = amax / (6·448)`). The `*_act_quant` helpers are
the offline activation quants the ops use internally, exposed for pre-quantized (`As`) pipelines;
`fp8_act_quant_block_dynamic` / `fp8_act_quant_tensor_wide` are their block-FP8 siblings;
`fp8_act_quant_tensor_wide(x, K, amax_upper_bound=...)` is the per-token quant of the tensor-wide and
row-wise formats, the optional bound capping each row's amax.

## Autotuning

Every kernel tunes itself per shape on first use and caches the result on disk, next to Triton's compiled kernels
(`TRITON_CACHE_DIR`, default `~/.triton/cache`). Concurrent ranks sharing that directory tune each shape once.
`FINEGRAINED_AUTOTUNE_CONFIG` controls it:

- `FINEGRAINED_AUTOTUNE_CONFIG=fast`: one measured config per shape, for quick correctness runs;
- `FINEGRAINED_AUTOTUNE_CONFIG='{"cache_dir": "/path"}'`: store the tuned results elsewhere.

Every option, the optimization coverage per kernel and the tests are in [DEVELOPMENT.md](DEVELOPMENT.md).
