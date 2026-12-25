# Updating the shared-memory predictor

`exact_memory_pruner` applies a kernel's allocation formula to the autotune candidates before Triton compiles them.
The model takes the launch arguments and the candidate config and returns shared-memory bytes. Tensor-memory columns,
where applicable, have their own formula. Keep compilation and inspection in the tests. For each modeled path,
production pruning compares the formula with the device limits. The formula selects the lowering for the active GPU
and Triton release. Add its allocation formula and regression probe whenever an optimization introduces a different
lowering.

TTGIR is target-specific. Check its `ttg.target` attribute before comparing allocations. The same `tl.dot`
can lower to `mma.sync` on Ada, `warp_group_dot` on Hopper, or `tc_gen5_mma` on datacenter Blackwell, with
different operand lifetimes and completion barriers.
Check the emitted operations as well as the config flags. On Ada, a descriptor load is emulated, and the
ordered grouped FP8 schedule can use ordinary pipelining even when the config requests warp specialization.

The CUDA backend runs both allocators after TTGIR lowering, at the start of the LLVM lowering stage.
An allocation-only probe can stop there for debugging. It still pays for selecting layouts, scheduling the
pipeline, and partitioning warps for that candidate. On B200 with stock Triton 3.8, the previous dense FP8
probe took a median 215 ms across 13 fitting cold specializations, compared with 426 ms for a full compile.
[Triton CUDA backend](https://github.com/triton-lang/triton/blob/v3.8.0/third_party/nvidia/backend/compiler.py#L367)

If a layout exchange resists a formula, measure its share of the legal grid and how often the tuner proposes it.
Consider a deferred allocator check only for a rare case with measured low overhead on cold tuning. Run the check
after the tuner proposes the candidate and before full compilation. Cache by the actual specialization, including
target, compiler, operand layouts, and launch options. Resource rejections do not consume a measured trial.

## Capture the real lowering

Start with the kernel decorator on the PR's base branch. Find its model in
[`pruning/`](torch-ext/finegrained_kernels/pruning/) and trace the new path through the load, MMA, and epilogue
helpers. Identify the reduction tile and the physical operand shapes first. For example, dgrad reduces over
`BLOCK_SIZE_N`, and fused gate/up can double the weight rows of a forward N tile.

Use the [allocation test helpers](tests/shared_memory.py). The tests run on CPU with explicit CUDA targets.
The target fixture supplies device limits and the operand-alignment checks use real CPU tensor addresses.

1. Use `capture_launch` on the public operator loaded through `get_kernel`. For a path autotuner, pin the path in the
   test so capture reaches the kernel being modeled.
2. Get candidates with `configs_without_shared_memory_pruning`. It lifts only the byte limit, retaining the geometry,
   compile guards, and any tensor-memory check. This makes over-limit byte counts observable without launching
   those configs.
3. Use `allocation_cases` to select one or two tiles per lowering. Cover every changed categorical path. These
   include pointer versus descriptor loads for each operand, the actual MMA lowering, operand swap, warp
   specialization, CTA count, reduction subtile count, loop or schedule kind, and input and output format.
   Include alignment, gather, scale placement, bias, and fused versus raw gate output when they change the
   generated operations. Use tile sizes, warp counts, and stage depths that distinguish the formulas. Sample
   both sides of a known lowering threshold or a device limit. A small tile can expose a different pack or
   scale exchange even when every configuration near the limit has matching bytes.
4. Use `allocate_config` for each selected config. It runs the production pre-hook, lowers the specialization
   to TTGIR, and runs the CUDA allocator stages. It returns the TTGIR with allocation offsets, the shared-memory
   bytes, and the tensor-memory columns. Save those with the config, Triton version, and target when a count
   disagrees. Use `compile_config` for checks that need full code generation.

## Translate the allocation into a formula

Read each `ttg.local_alloc` in TTGIR. Its memdesc gives the physical tile shape, storage type, and, for pipelined
loads, the number of slots. Trace its users to distinguish the operand, scale, decoded tile, and barrier allocations.
Check the inferred sizes by kind with `assert_shared_allocations`. The dense tensor-FP8 tests show this check
alongside the byte check. [Allocation tests](tests/test_shared_memory.py)

- **Operand and scale rings.** Count the slots Triton allocated. A consumer can keep a tile live across an async
  MMA, and some pipelines lower with fewer slots than the requested stage count. Packed FP4 occupies one byte
  per two values before decoding. Count the physical scale tile after broadcast or packing where it is staged.
  Check alignment at the copy instruction's minimum width. A batched block-FP8 kernel can still pipeline an
  offset FP32 token one element at a time. A one-byte offset can make the FP8 token load synchronous.
  A synchronous weight tile can share its slot with a later conversion.
- **Barriers and warp-specialized state.** Identify the ready and completion arrays separately. Check which are
  shared between transfers and which are separately aligned. A 64-bit barrier contributes eight bytes before
  padding. Use `shared_memory_end` for buffers that the allocator places consecutively with that helper's
  alignment. Check the order in the compiler output before using it. Warp specialization also packs its
  captured arguments and reserves one state byte per worker warp in the largest partition set. Count the
  worker warps from `ttg.warp_specialize` after warp allocation. The launch's `num_warps` counts the default
  warp group. [Triton allocation pass](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Analysis/Allocation.cpp)
- **Layout-conversion scratch.** Some `ttg.convert_layout` operations reserve shared memory without an explicit
  `ttg.local_alloc`. Check the shared-memory allocation pass's `allocation.offset` and `allocation.size`
  attributes when the explicit allocations alone cannot explain the total. Trace where the conversions run
  relative to the live buffers. The epilogue can reuse storage from the main loop. Count simultaneous live
  regions and alignment, using a maximum for regions that reuse the same space. Include the physical store
  width for FP32 raw gate output and packed output formats. An indexed dgrad store can exchange FP32 values
  before casting to BF16, so count the conversion's operand type. Packed FP4 on pre-Blackwell CUDA targets can
  also exchange a different layout from the Blackwell word-decoding path. In the grouped MX scalar path,
  the FP32 token exchange and the exchange of reduced scale groups reuse one shared slot. Both are implicit
  layout conversions, so inspect their sizes even when TTGIR has no `ttg.local_alloc`.
- **Tensor memory.** On Blackwell, also inspect the `ttng.tmem_alloc` operations and `metadata.tmem_size`.
  A warp-specialized FP8 dot can double-buffer its accumulator. An inline activation cast can live in tensor
  memory alongside that accumulator. Test both limits when the kernel uses both memory spaces.

Put the formula alongside the owning kernel family and reuse existing allocation helpers where the physical
layouts agree. Derive the terms from the allocation shape and placement. Keep a short comment citing the
compiler observation that explains any version or lowering branch. Recompile the same cases on each relevant
released Triton version and GPU target. When the allocator changes, find the changed buffer or layout exchange
and update that term. Keep per-config byte dumps in the test logs.

### Reuse the same rules across kernels

Describe each lowering by its physical operations. For each operand, record its tile dimensions, storage
width, load instruction, number of in-flight copies, and any decode or layout exchange. For each barrier
or capture, record its size, alignment, and the operations that keep it live. Use those inputs to find the
largest allocation extent. Check a size or stage count on both sides of any change in instruction, layout,
or lifetime.

A persistent warp-MMA loop is one example. The operand tiles and the output conversion can share space.
The ready and empty barriers survive the conversion in the confirmed Triton 3.9 path, so their space is
added after taking the maximum of the two regions. In Triton 3.8 the barriers belong to the loop's region.
Both grouped BF16 and swizzled grouped MX use `persistent_store_smem` for this rule. Their callers supply
the operand and output sizes because the packed MX store has a different physical layout.

Treat padding and buffer order as allocator rules. If the maximum of the live-byte sums disagrees with
the compiler, use the allocation offsets to identify which buffers the allocator separated or reused.
Look for a reusable rule such as a barrier array's starting alignment. A byte delta from one configuration
gives a regression case. Derive the change in the rule before applying it to neighbors.

For a warp-MMA layout exchange, record the register, lane, and warp bits in both layouts. The same tile can
need different amounts of shared memory when act order changes the output from a vector store to an indexed
store. `mma_v2_output_scratch` derives the blocked store layout from its vector width, then computes which
register repetitions the CUDA shared-memory swizzle can reuse. Its result depends on the layouts and available
shared-memory instructions. Check both the layout annotations and the allocation bytes when Triton changes
either. [Triton swizzle implementation](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Tools/GenericSwizzling.cpp)

Check the row stride separately from the base address. In SM12x dgrad, a pointer activation with a
16-byte-aligned row stride can still use scalar loads if the stride is indivisible by 32 bytes. For the
sliced reduction, the activation exchange converts from a scalar blocked layout to an MMA layout whose
warp bits select reduction slices. `mma_v2_sliced_a_scratch` builds those two layouts and uses the same
swizzle calculation as the indexed output exchange.

Blackwell's warp-MMA INT2 and INT4 dgrad paths use that swizzle calculation for the weight decode too.
The source gives each thread two adjacent BF16 values after unpacking. The destination's warp bits
come from the MMA tile. A change in the warp split can halve the shared exchange even when the
encoded weight rings stay the same.

The swapped Hopper MXFP4 loop uses the same calculation for the descriptor-fed weight. The packed
copy width defines the source layout after FP4 decoding. The target is WGMMA's register operand.
Triton 3.8 also materializes a BF16 weight tile beside this exchange.

For concurrent warp partitions, check whether the allocator initially overlays their scratch slots.
Hopper's WGMMA specialization can place two consumer exchanges at the same initial offset, then move
the second exchange and any conflicting rings. The final extent follows from the ring and exchange
sizes and their conflicts. The dgrad model computes that placement for the small set of live buffers,
so changing the tile or stage depth follows the same rule.

For an unfamiliar layout exchange, compare the source and destination layouts and their element widths.
The allocator sizes one repetition of the chosen shared-memory layout per CTA. Some dimensions that are
register-local on both sides can repeat through one allocation. The compiler groups the rest into a
shared-memory tile to satisfy its vectorization and bank constraints. Derive the dimensions of that tile
for the layouts this lowering produces. [Triton layout calculation](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Tools/GenericSwizzling.cpp)

For warp-specialized state, count the largest register tensor in each worker partition. For example, a
grouped dgrad worker copying the activation has a pointer tensor for one reduction subtile, while the
weight decode worker holds that subtile in BF16 or FP32. Triton estimates twice the register footprint
of the largest tensor in each partition. It repeatedly halves a partition when that tensor fits in the
new per-thread register budget and the partition still meets its instruction minimum. The allocator rounds
the extra warps up to a multiple of four. Verify the partition sizes before modeling where their state
bytes fit among the barriers. Add the default warps to the rounded worker count and compare the
result with `ttg.total-num-warps` and the CTA thread limit. The B200 Triton 3.8 FP8 weight-descriptor
subtiles can allocate 36 warps even when both memory resources fit. In the dense and grouped dgrad
formulas, a shared memdesc capture
takes eight bytes plus four per dimension. A TMA descriptor or TMEM handle takes eight bytes.
The paired FP16 casts share captures, and Triton 3.8 carries a separate TMEM worker across two
subtiles. Those changes affect both the capture size and the order of the barrier and worker-state
allocations. [Triton partition warp optimizer](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/OptimizePartitionWarps.cpp)

Treat tensor-memory rows and columns as separate dimensions. Two live 64-row accumulators can share a
column range by using different rows. A 64-by-512 layout can interleave its two 256-column blocks across
the rows and occupy both halves. Count the rows used by a converted MMA operand too, including any
instruction requirement that puts it on the same rows as its accumulator. Compare the resulting extent
and the hardware allocation limit. [Triton tensor-memory allocator](https://github.com/triton-lang/triton/blob/v3.9.0/lib/Dialect/TritonNvidiaGPU/Transforms/TensorMemoryAllocation.cpp)

## Check the result

For each compiled probe, require both of these equalities in the regression test.

```python
assert model(config, launch) == allocation.shared
assert (repr(config) in kept) == (allocation.shared <= device_limit)
```

Build `kept` with the production early pruner and `device_limit` with `sm_shared_memory_limit()`.
If the path uses tensor memory, lift both limits when collecting candidates. Compare the predicted
columns with `allocation.tmem` and use both limits for the fit assertion. When the grid spans a limit, verify examples that fit and examples that exceed it. Report byte
mismatches, false keeps, and false drops separately, with the GPU and Triton version. A byte mismatch still
requires investigation when the fit decision agrees.

Run `pytest -n auto tests/test_shared_memory.py` from the package directory. For runtime validation, run focused
GPU operator tests with `FINEGRAINED_AUTOTUNE_CONFIG='{"n_trials": 24, "strict": true}'`, then force representative
surviving configs through the existing numerical sweep. Verify the memory limit for each launch
the sweep makes, including FP32 raw output when the gated numerical test also runs an unfused projection.
Run `ruff check finegrained-kernels`. Keep performance choices as autotune candidates.
