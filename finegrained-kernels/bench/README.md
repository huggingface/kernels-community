# finegrained-kernels bench

`bench_moe.py` benchmarks the local **finegrained-kernels** kernel against third-party kernels and
`transformers@main` (whose `finegrained_fp8` integration loads the legacy `finegrained-fp8` hub
kernel), on real model shapes.

## What it compares

One figure contains every model and quantization recipe, including Llama 4 rowwise FP8 and
FP8/integer weight-only cases. Its five rows are **decode | prefill** subplot pairs:

- **quantized** — the MoE at every impl's best: `moe_fused_*` against DeepGEMM, vLLM, FlashInfer,
  `transformers@main` and `triton_kernels`. Each impl contributes the shape it has —
  fused where there is one, the two-GEMM shape for `transformers@main`, which has only that. There
  is no fused/unfused split in the figure: it is an internal distinction of ours that most of these
  baselines do not have. The unfused arm is included where a problem requests it.
- **quantized weight-only** — the FP8 / integer weight-only MoE recipes (raw BF16 activations)
- **linear quantized** — one qkv-shaped `matmul_2d` linear per model, in its deployment format
- **linear weight-only** — the same linear with FP8 / integer weight-only weights
- **unquantized (BF16)** — fused vs transformers `grouped_mm`/`batched_mm`, SonicMoE, vLLM,
  DeepGEMM BF16 and megablocks

Baselines, one module per library under `arms/` (each runs only on the formats it supports):

| Library | Module | Arms |
| --- | --- | --- |
| transformers | `arms/hf_transformers.py` | `transformers@main` (quantized experts through the `finegrained-fp8` hub kernel), `grouped_mm` / `batched_mm` (BF16) |
| DeepGEMM | `arms/deepgemm.py` | FP8, FP4, BF16 (through transformers' DeepGEMM integration) |
| vLLM | `arms/vllm.py` | `fused_moe`, CUTLASS FP8/FP4 GEMMs, Marlin (FP8 W8A16, MXFP4, INT4/INT8), ExLlama |
| humming | `arms/humming.py` | vLLM's Humming linear and MoE backends |
| FlashInfer | `arms/flashinfer.py` | TRT-LLM routed MoE (block / per-tensor FP8, FP4, MXINT4), CUTLASS fused MoE, `mm_fp4` / `mm_mxfp8`, SVDQuant linear |
| torch / cuBLAS | `arms/pytorch.py` | `scaled_grouped_mm`, `scaled_mm` (linear rows, and per expert for row-wise MoE), runtime dequant + BF16 GEMM (`torch_weight_only`) |
| FBGEMM / MSLK | `arms/fbgemm.py` | rowwise FP8 grouped GEMM |
| OpenAI triton_kernels | `arms/triton_kernels.py` | MXFP4 experts (transformers' GPT-OSS path) |
| SonicMoE / megablocks | `arms/sonicmoe.py`, `arms/megablocks.py` | BF16 MoE (megablocks' dMoE) |
| nvfp4-gemm | `bench_moe.py` (linear rows) | transformers' `NVFP4Linear` kernel |
| finegrained-kernels | `arms/finegrained.py` | ours, plus the reference arms: runtime and load-time dequantize + our BF16 GEMM |

Each is import-guarded: a missing dependency skips that baseline instead of failing the run. `bench_moe.py` holds
the problems, the `ARMS` registry, timing, CSV and plotting; `common.py` the CLI, device state and the helpers
several libraries share.

Every cell runs in three modes: `eager`, `cudagraph` (decode's deployment mode), and
`compile` (`torch.compile(max-autotune, fullgraph)`). Failures stay in the CSV; the other modes
still run. Decode shows CUDA graph latency and prefill shows eager latency, on logarithmic axes
so slow baselines do not flatten the faster kernels. Missing deployment-mode timings use red ✕
markers; decode falls back to dotted eager bars when available. In both
columns, a hatched outline shows compiled latency when it is faster. Every format uses these
same plotting rules; the ordinary Torch weight-only arm also supplies its compiled measurement.

Each case runs in a fresh process, including single-GPU runs, so an optional baseline's CUDA
fault cannot invalidate later cases. The legacy finegrained-fp8 MX prefill readers behind
`transformers@main` use 32-bit expert offsets, so that arm skips weight stacks above 2 GiB.

On CUDA, every mode cycles through banks whose **active** weights exceed **twice the device's
L2 cache**. For MoE, active bytes count only the routed experts, including weight scales, and
a bank swaps the routed experts with unrouted ones of the same stack (routing logits permuted
alike), so every arm keeps one checkpoint; a stack too small for disjoint expert sets rotates
copies instead. Dense layers count the whole matrix and rotate copies. Each bank has
independent copies of the inputs, so compilation cannot share activation quantization or
routing across invocations. The timed callback returns every bank's output;
reported latency is its elapsed time divided by the bank count. Reuse inside one forward is
preserved. Prepared weight views and scales keep static addresses so compiled replay does not
warm them with staging copies. No cache-flush kernel or profiler time is included in graph latency.
Under eager timing, consecutive banks also overlap one launch's host overhead with the previous
bank's GPU work, so eager latency is a steady-state per-call figure, not a cold single call.

CSV rows record `cache_policy`; logs show bank counts, active bytes and checkpoint
storage. Insufficient memory fails explicitly; it never falls back to warm weights. Replotting
or merging old CSVs without matching cache metadata requires rerunning the benchmark. XPU
retains its existing backend timing behavior and is labeled `backend_default`, not CUDA cold.
The committed figure uses this cold-weight policy.

## The pre-swizzled fast path

By default the finegrained-kernels arm feeds **pre-swizzled** (`SWIZZLE_32_4_4`) MX weight scales,
so its numbers reflect the tcgen05 fast path. Only MX weights on 128-aligned dims are swizzled
(the routed guard rejects non-128 gate/N); block-fp8 and BF16 stay affine. Pass `--no-preswizzle`
to measure the affine path instead.

Correctness is cross-checked in-run: each baseline's output is compared to the finegrained-kernels
anchor (`parity-vs-finegrained-kernels`, normalized maximum absolute difference). What the number means, by regime:

- **fp8 ~3e-3 / MX ~1e-2 / fp4 ~5e-2** — arms that share our activation quant: only reduction order
  and epilogue rounding differ.
- **up to ~1e-1** — stacks with their own act-quant kernels (TRT-LLM, vLLM, transformers@main,
  NVFP4Linear): the two arms quantize the activations independently (E4M3 has a 3-bit mantissa,
  E2M1 a 1-bit one, so two roundings of the same value differ by up to ~6% / ~25% per element) and
  the two quantized intermediates go through a second GEMM. These are measured values, not a
  bound, and this oracle cannot tell that regime apart from a bug of the same magnitude — the model
  smokes (generation) and the torch-reference tests carry that.
- **of order 1 (measured 1.3–1.7)** — a likely layout or routing mismatch. A wrong gate|up row order (pairing the wrong halves in
  the GLU) or a routing error lands here, which is how the stacked-vs-interleaved feed was caught.

The bench's gate|up weights are STACKED (`[gate; up]`); the finegrained-kernels arms are fed the
row-interleaved view (`_interleave_gate_up`) because the kernels read gate|up interleaved.

## Running

```bash
python bench/bench_moe.py                    # full grid, single GPU -> bench_moe.csv + bench_moe.png
python bench/bench_moe.py --gpus 8           # 8 GPUs take cases from one shared queue, then merge + plot
python bench/bench_moe.py --gpus 5 --devices 3,4,5,6,7   # the same queue on GPUs 3-7
python bench/bench_moe.py --smoke            # fast everything-compiles pass (fast-mode tunes, 256-tok prefill)
python bench/bench_moe.py --no-preswizzle    # affine MX scales instead of the fast path
python bench/bench_moe.py gpt-oss            # substring filter on row/problem names
python bench/bench_moe.py --replot           # rebuild the figure from an existing bench_moe.csv
python bench/bench_moe.py --mock             # no GPU: random latencies to validate the figure layout
```

Outputs land beside the script (`bench/bench_moe.csv`, `bench/bench_moe.png`). Neither is
committed: upload a refreshed figure to the Hub and link it from the PR (the top-level README embeds
the Hub copy); the CSV is git-ignored (`bench/*.csv` in the repo's `.gitignore`) and regenerated per machine. Requires the bench env: `transformers`
(with the `integrations.{deepgemm,moe,sonicmoe,mxfp4}` helpers), `kernels`, DeepGEMM, and a
Blackwell (sm_100) GPU. **Don't run under concurrent GPU load** — the latencies won't be trustworthy.
