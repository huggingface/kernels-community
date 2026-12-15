# finegrained-kernels internals

For contributors: what each kernel can use, how the tuner works and how to test. Using the kernels: [README](README.md).

## Optimization coverage

Which optimizations each kernel can use, grouped by what they improve. Rows are the kernels per family (the recipes they serve are in the format matrix in the [README](README.md)); a cell is what the kernel's tuning grid, constexprs and pruners allow. Where a cell is 🟠, the fencing pruner's docstring says where and why.

🟢 available (a tuner axis or config; 🟢* always on) · 🟠 fenced or partial: pruned in some regime · 🔴 not implemented where it would plausibly apply · ⚪ not applicable (⚪† deliberately absent, measured not to win)

Where a kernel has alternative launch paths (prefill dequantization or staging against the in-loop conversion, a cuBLAS route against the Triton kernel), the path tuner (`path_autotune`) times the valid ones per shape bucket and keeps the fastest, cached like a kernel config; there are no fixed size thresholds. A 🟠 there means the path is only valid for some recipes (e.g. no fused GLU or bias). The INT 2D cuBLAS route is the prefill dequantization into cuBLAS; its static activation scale is quantized inline (on load) or offline (one pass first), also as timed. The 2D MX and static FP8 activation quantization (inline on load or one offline pass) is timed the same way.

On Blackwell (sm_10x) with Triton >= 3.9, a few recipes also offer a `gluon` path, written in Gluon (`gluon/`) for what
stock Triton cannot express (explicit warp roles, tensor-memory partials, two-CTA MMAs). The path tuner times it
against the Triton kernels like any other path:

- fused MoE (`moe_fused_grouped`), small batches: 128x128 block-dynamic FP8 without bias, tensor / row-wise FP8, and
  MXFP4 weight-only (W4A16), all with the gate|up GLU fused;
- SVDQuant NVFP4 `matmul_2d`, prefill: a two-CTA GEMM with the low-rank correction (per-tensor globals, ranks that
  are a multiple of 16 up to 240).

### Scheduling and launch

How work is spread over the GPU and how launches overlap.

| Family | Kernel | warp spec. | persistent | small-tile grid | tile order | packed schedule | PDL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2D | block FP8 (dynamic act) | 🟠 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | block FP8 (static act) | 🟠 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | tensor / row-wise FP8 | 🟠 | 🟢 | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | MXFP8 / MXFP4 / NVFP4 | 🟢 | 🟠 | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | MX weight-only (W4A16 / W8A16) | 🟢 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | FP8 weight-only | 🟢 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟠 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| 2D | BF16 / FP16 | 🟢 | ⚪† | ⚪ | 🟢 | ⚪ | 🟢* |
| batched | block FP8 (dynamic act) | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | block FP8 (static act) | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | tensor / row-wise FP8 | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | MXFP8 / MXFP4 / NVFP4 | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | MX weight-only (W4A16 / W8A16) | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | FP8 weight-only | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | BF16 / FP16 | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ | 🟢* |
| grouped | block FP8 (dynamic act) | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | block FP8 (static act) | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | tensor / row-wise FP8 | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | MXFP8 / MXFP4 / NVFP4 | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | MX weight-only (W4A16 / W8A16) | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | FP8 weight-only | 🟠 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |
| grouped | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟠 | 🟢* | 🟢 | 🟠 | 🟠 | ⚪ |
| grouped | BF16 / FP16 | 🟢 | 🟢* | 🟢* | 🟠 | 🟠 | ⚪ |

### Memory and data movement

How operands and scales are read.

| Family | Kernel | TMA A | TMA B | TMA gather | row padding | swizzled scales | prefill dequant |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2D | block FP8 (dynamic act) | 🟠 | 🟠 | ⚪ | 🟢* | ⚪ | ⚪ |
| 2D | block FP8 (static act) | 🟠 | 🟠 | ⚪ | 🔴 | ⚪ | ⚪ |
| 2D | tensor / row-wise FP8 | 🟠 | 🟠 | ⚪ | 🟢* | ⚪ | ⚪ |
| 2D | MXFP8 / MXFP4 / NVFP4 | 🟢 | 🟢 | ⚪ | 🟢* | 🟠 | ⚪ |
| 2D | MX weight-only (W4A16 / W8A16) | 🟢 | 🟢 | ⚪ | ⚪ | ⚪ | 🔴 |
| 2D | FP8 weight-only | 🟢 | 🟢 | ⚪ | ⚪ | ⚪ | 🟢 |
| 2D | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟠 | 🟢 | ⚪ | ⚪ | ⚪ | 🟠 |
| 2D | BF16 / FP16 | 🟠 | 🟠 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | block FP8 (dynamic act) | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | block FP8 (static act) | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | tensor / row-wise FP8 | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | MXFP8 / MXFP4 / NVFP4 | ⚪ | 🟢 | ⚪ | ⚪ | 🟠 | ⚪ |
| batched | MX weight-only (W4A16 / W8A16) | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | FP8 weight-only | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | BF16 / FP16 | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ |
| grouped | block FP8 (dynamic act) | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | ⚪ |
| grouped | block FP8 (static act) | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | ⚪ |
| grouped | tensor / row-wise FP8 | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | ⚪ |
| grouped | MXFP8 / MXFP4 / NVFP4 | 🟢 | 🟢 | 🟠 | ⚪ | 🟠 | ⚪ |
| grouped | MX weight-only (W4A16 / W8A16) | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | 🟠 |
| grouped | FP8 weight-only | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | 🟢 |
| grouped | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | 🟢 |
| grouped | BF16 / FP16 | 🟢 | 🟢 | 🟠 | ⚪ | ⚪ | ⚪ |

### Compute

How much of the MMA each tile uses. *Scale off weight tile*: a coarse weight scale lands on the K step's partial, the activation tile or the output instead of every decoded weight value (the FP8 and integer weight-only `SCALE_MODE` axes; the W8A8 recipes always scale the partial or the output).

| Family | Kernel | native scaled MMA | swap-AB decode | scalar GEMV | split-K | tile pipeline | weight on MMA lhs | cuBLAS route | scale off weight tile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2D | block FP8 (dynamic act) | 🟠 | ⚪† | 🔴 | 🟢 | 🟠 | ⚪ | 🟠 | 🟢* |
| 2D | block FP8 (static act) | ⚪ | 🔴 | 🔴 | ⚪† | ⚪ | ⚪ | 🔴 | 🟢* |
| 2D | tensor / row-wise FP8 | ⚪ | 🟠 | 🔴 | ⚪† | 🟢 | ⚪ | 🟠 | 🟢* |
| 2D | MXFP8 / MXFP4 / NVFP4 | 🟠 | 🟠 | 🟠 | 🟢 | 🟢 | ⚪ | 🟠 | ⚪ |
| 2D | MX weight-only (W4A16 / W8A16) | 🟠 | 🔴 | 🔴 | 🔴 | ⚪ | 🟢 | 🔴 | ⚪ |
| 2D | FP8 weight-only | ⚪ | 🟠 | 🔴 | ⚪† | ⚪ | 🔴 | 🟠 | 🟠 |
| 2D | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | ⚪ | 🟠 | 🟠 | 🟠 | ⚪ | 🔴 | 🟠 | 🟠 |
| 2D | BF16 / FP16 | ⚪ | 🟠 | ⚪ | ⚪ | ⚪ | ⚪ | 🟠 | ⚪ |
| batched | block FP8 (dynamic act) | 🔴 | 🟠 | 🔴 | ⚪† | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | block FP8 (static act) | ⚪ | 🟠 | 🔴 | ⚪† | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | tensor / row-wise FP8 | ⚪ | 🟠 | 🔴 | ⚪† | ⚪ | ⚪ | ⚪ | 🟢* |
| batched | MXFP8 / MXFP4 / NVFP4 | 🟠 | 🟠 | 🟢 | ⚪† | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | MX weight-only (W4A16 / W8A16) | 🟠 | 🟠 | 🟢 | 🔴 | ⚪ | ⚪ | ⚪ | ⚪ |
| batched | FP8 weight-only | ⚪ | 🟢 | 🔴 | ⚪ | ⚪ | ⚪ | ⚪ | 🟠 |
| batched | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | ⚪ | 🟠 | 🟢 | ⚪† | ⚪ | ⚪ | ⚪ | 🟠 |
| batched | BF16 / FP16 | ⚪ | 🟢 | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ |
| grouped | block FP8 (dynamic act) | 🟠 | 🟢 | ⚪ | ⚪ | 🟢 | ⚪ | ⚪ | 🟢* |
| grouped | block FP8 (static act) | ⚪ | ⚪ | ⚪ | ⚪ | 🟢 | ⚪ | ⚪ | 🟢* |
| grouped | tensor / row-wise FP8 | ⚪ | ⚪ | ⚪ | ⚪ | 🟢 | 🟢 | ⚪ | 🟢* |
| grouped | MXFP8 / MXFP4 / NVFP4 | 🟠 | ⚪ | ⚪ | ⚪ | 🟢 | 🟢 | ⚪† | ⚪ |
| grouped | MX weight-only (W4A16 / W8A16) | 🟠 | ⚪ | 🟠 | ⚪ | 🟢 | 🟢 | ⚪ | ⚪ |
| grouped | FP8 weight-only | ⚪ | 🟢 | ⚪ | ⚪ | 🟢 | 🟢 | ⚪ | 🟠 |
| grouped | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | ⚪ | ⚪ | 🟠 | ⚪ | 🟢 | 🟢 | ⚪ | 🟠 |
| grouped | BF16 / FP16 | ⚪ | ⚪ | ⚪ | ⚪ | 🟢 | 🟢 | ⚪ | ⚪ |

### Fusion

Work done without an extra pass or launch.

| Family | Kernel | act quant | fused GLU | unstacked gate | raw gate\|up | fused requant |
| --- | --- | --- | --- | --- | --- | --- |
| 2D | block FP8 (dynamic act) | 🟢* | 🟢 | ⚪ | 🟢 | 🔴 |
| 2D | block FP8 (static act) | 🟢 | 🟢 | ⚪ | 🟢 | 🔴 |
| 2D | tensor / row-wise FP8 | 🟢* | 🟢 | ⚪ | 🟢 | ⚪ |
| 2D | MXFP8 / MXFP4 / NVFP4 | 🟢 | 🟢 | ⚪ | 🟢 | 🟠 |
| 2D | MX weight-only (W4A16 / W8A16) | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |
| 2D | FP8 weight-only | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |
| 2D | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟢 | 🟢 | ⚪ | 🟢 | ⚪ |
| 2D | BF16 / FP16 | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |
| batched | block FP8 (dynamic act) | 🟢* | 🟢 | 🟢 | 🟢 | 🟢 |
| batched | block FP8 (static act) | 🟢 | 🟢 | 🔴 | 🟢 | 🟢 |
| batched | tensor / row-wise FP8 | 🟢 | 🟢 | 🔴 | 🟢 | ⚪ |
| batched | MXFP8 / MXFP4 / NVFP4 | 🟢 | 🟢 | ⚪ | 🟢 | 🟢 |
| batched | MX weight-only (W4A16 / W8A16) | ⚪ | 🟢 | 🟢* | 🟢 | ⚪ |
| batched | FP8 weight-only | ⚪ | 🟢 | 🔴 | 🟢 | ⚪ |
| batched | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟢* | 🟢 | 🟢* | 🟢 | ⚪ |
| batched | BF16 / FP16 | ⚪ | 🟢 | 🔴 | 🟢 | ⚪ |
| grouped | block FP8 (dynamic act) | 🟢* | 🟢 | ⚪ | 🟢 | 🟢 |
| grouped | block FP8 (static act) | 🟢 | 🟢 | ⚪ | 🟢 | 🟢 |
| grouped | tensor / row-wise FP8 | 🟢 | 🟢 | ⚪ | 🟢 | ⚪ |
| grouped | MXFP8 / MXFP4 / NVFP4 | 🟢* | 🟢 | ⚪ | 🟢 | 🟢 |
| grouped | MX weight-only (W4A16 / W8A16) | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |
| grouped | FP8 weight-only | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |
| grouped | INT2/4/8 (GPTQ, AWQ, SmoothQuant) | 🟢* | 🟢 | ⚪ | 🟢 | ⚪ |
| grouped | BF16 / FP16 | ⚪ | 🟢 | ⚪ | 🟢 | ⚪ |

CSF-compressed NVFP4 weight scales (a checkpoint's losslessly compressed E4M3 scale bytes) are
prepared once at load: `prepare_nvfp4_csf_scales(fixed, exceptions)` validates the streams and
returns `(fixed, exceptions, expert_offsets)`. Pass them to the ops as `Bs=fixed` with
`b_scale_exceptions` / `b_scale_exception_offsets` (the MoE forwards take
`*_proj_scale_exceptions` / `*_proj_scale_exception_offsets` beside `*_proj_scale_inv`), and each
op decodes them before its GEMM, only the experts with routed rows. To keep dense scales instead,
decode once with `decompress_nvfp4_csf_scales`.

## Autotuning

Every kernel is tuned by a Tree-structured Parzen Estimator (TPE, the Bayesian search Optuna
uses) autotuner with per-shape disk caching, config pruners
that fence compiler bugs and can't-win regions per (arch, format), and failed-compile memoization.

> [!NOTE]
> Kernels are tuned on cold weights, as in a model where each layer's weights come from HBM. A
> kernel declaring `cold_banks` (the forward GEMMs, through `autotune.timing.gemm_cold_banks`) is timed in a
> CUDA graph that cycles through more than twice L2 of distinct weights: a routed call is rerouted
> to other experts of its stack, a dense weight is copied. When memory runs short, the tune runs
> partly warm and its result is not cached. Other kernels, non-CUDA devices and user timing hooks
> keep Triton's timing, which clears L2 before each measurement.

`FINEGRAINED_AUTOTUNE_CONFIG` overrides the tuner for every kernel, read when the kernels are
imported. For correctness runs, `FINEGRAINED_AUTOTUNE_CONFIG=fast` measures one configuration per
shape (retrying failed candidates) and skips the search phases. For finer control it takes inline
JSON or a path to a JSON file; `"mode": "fast"` there composes with explicit keys, which win.
Unknown modes or keys raise. Keys are the tuner's options:

- `n_trials`: configs measured per shape (trial budget).
- `strict`: abort a tune on the first config that fails to compile or run, as the tests do
  (by default up to `n_trials` failures are tolerated).
- `runoff`: remeasure the finalists before crowning one (default `true`).
- `basin_probes`: measure one anchor per categorical basin before the TPE (default `true`).
- `max_refine_iters`: coordinate-refinement iterations (default `5`; `0` disables it).
- `max_pair_trials`: two-axis neighbors of the refined winner measured after refinement (default `24`;
  `0` disables the pair step).
- `compile_workers`: threads that compile a tune's configs ahead of timing when it measures every pruned
  config (default `0`: compile on first launch).
- `force`: pin choices instead of tuning them:
  - `{"num_ctas": 2}`: only configs with these values, for every kernel (axes a kernel lacks are ignored);
  - `{"<kernel name>": {"num_ctas": 2}}`: the same for one kernel;
  - `{"<function name>": "<path>"}`: a path tuner choice, e.g. `{"int_weight_only_matmul_2d": "offline_dequant"}`.
- `log_path`: append every measured config's timing as JSONL.
- `cache_dir`: where tuned results are stored (default: Triton's cache directory, `TRITON_CACHE_DIR` or
  `~/.triton/cache`, one hash-named directory per tuning key next to the compiled kernels).
- Debugging: `key_log_path` (tune-cache key decisions), `call_count_path` (per-kernel host launch
  counts, written at exit), `tracebacks` (full failure tracebacks), `lock_timeout` (seconds to wait
  for another rank's tune, default `1800`).

## Tests

Run the shared-memory predictor tests with `pytest -n auto tests/test_shared_memory.py` from this directory.
They use CPU tensors and explicit CUDA compiler targets. The CUDA build of PyTorch and the Triton NVIDIA
compiler can run these checks on a host without GPUs. See the [shared-memory predictor guide](SHARED_MEMORY.md)
for adding a lowering or interpreting an allocation trace.

`pytest tests/` — op-level scenarios against an independent dequantize-and-matmul torch oracle
(`tests/test_ops.py`), fused-vs-unfused MoE parity (`tests/test_moe.py`), quant-helper references
(`tests/test_act_quant.py`), and autotuner/pruner guards (`tests/test_autotuner.py`). `pytest -n 8`
pins one GPU per xdist worker. `-m "not slow"` skips the multi-process determinism and
forced-config sweep tests.
