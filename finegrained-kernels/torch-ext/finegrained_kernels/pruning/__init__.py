# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Autotuning configs and pruners: one module per kernel family (``dense``, ``batched``, ``grouped``) and ``shared``."""

# ── config pruners ────────────────────────────────────────────────────────────
# Every guard exists for one of four reasons; the map (pruner -> rule -> attached to):
#
#   SILENTLY-WRONG configs (must be pruned, the tuner would time and pick them):
#     block_within_dim_pruner   BK not dividing K over-reads rows (maskless K-loops) —
#                               tensor/weight-only/full-precision 2D+batched+grouped, and the
#                               first stage of mx_config_pruner, whose BN|N stage is scoped
#                               to the mx-dynamic AFFINE arm (its grouped scale gather has no
#                               wrap; swizzled masks its N tail). The weight-only batched and
#                               grouped kernels carry their own ungated BN|N stages.
#     scalar "scalar" -> BM=1   the scalar GEVM broadcasts wrong at BM>1 (config builder)
#     descriptor_needs_prequant_pruner  raw-A inline-quant arm reads a_ptrs, dead under a
#                               descriptor mode — static 2D
#     weight_only_swap_scope_pruner  swapped dot is implemented for batched integer FP8;
#                               the other batched weight-only kernels swap only for scalar
#                               decode, which requires the weight-rows-major layout
#     mma_trap_ok               swapped dot_scaled BK<128 (sticky 716), single-trip
#                               accumulator-init miscompile, width > 256 (sticky trap),
#                               packed-fp4 GATE BN<64 silent zeros — mx 2D/batched/grouped;
#                               raises when empty (never falls back to a miscompile)
#     gate_stacked_tmem_trap_pruner  GATE 2*BN=512 acc overflows tensor memory undetected
#                               at exactly BN=256/BM=64 (checker gap -> sticky 716) —
#                               weight-only grouped; raises when empty
#     block_dynamic_mma_width_pruner  the same width trap on the bd implicit dot_scaled
#                               arm (GATE 2*BN) — bd 2D only (grouped/batched bd pin their
#                               N tile to the quant block, within the cap); UE8M0-As-gated
#     scale_subblock_pruner (whole-block clause)  a tile wider than the quant block reads
#                               one scale across two blocks; raises when the grid has no
#                               fitting tile — bd/static batched
#   COMPILER BUGS / unsupported combos on this triton+arch (benign inf, pruned to save
#   compiles and to keep can't-win configs from poisoning the TPE densities):
#     warp_spec_compile_guard_pruner   WS compiles iff (BN if swapped else BM)>=64 &
#                               num_warps%4==0 — bd/tensor/mx/weight-only/fp 2D+grouped
#     gated_pointer_weight_warp_spec_pruner  GATE+pointer-weight WS lowering failures —
#                               weight-only grouped
#     affine_scale_warp_spec_pruner    affine scale gather's other=0.0 can't take
#                               ttg.partition under WS — mx-dynamic grouped
#     nvfp4_native_ok (mx_config_pruner)  E4M3-scale dot_scaled PassManager-fails off the
#                               native staging: M operand < 128, num_warps outside {4, 8},
#                               or a weight-only kernel (no As — never native)
#     descriptor_support_pruner     Descriptor strides and gather architecture — descriptor-axis kernels
#     smem_pruner               IR allocation bounds (B200-verified, keep-side error) —
#                               bd/static/mx/weight-only 2D; tensor/fp grouped; mx batched;
#                               the off-sm_10x fallback of exact_memory_pruner
#     exact_memory_pruner       exact sm_10x shared/tensor-memory models from the TTGIR allocations
#                               (zero false keeps/drops on the sampled launches) — tensor batched;
#                               mx/mx-weight-only/int-weight-only/block-FP8-weight-only grouped
#   RACE guards (Triton 3.7.1 pipeliner, per-loop-structure flake maps):
#     block_dynamic_grouped_matmul_pruner   WS-only at BM>=64, non-WS below (disjoint) —
#                               bd + static grouped (plain and GATE arms, same loop)
#     block_dynamic_2d_warp_spec_pruner  bd 2D WS compile-fail laws: w16+WS at any tile,
#                               and the implicit dot_scaled arm (UE8M0 As, native-M tile)
#                               + WS — bd 2D only (COMPILER BUG class, listed here next to
#                               its sibling)
#   TPE-POISON fences (valid configs that can't win in a regime):
#     scalar_max_m_pruner       scalar above M=64 (prefill GEVM) — mx 2D
#     mx_config_pruner poison fences   the dot arm where the
#                               native MMA exists (A/B'd 2026-07-14; weight-only kernels
#                               keep dot), mma_poison_ok: no-swap BK<128 where 128 divides K
#                               (basin claim) + swapped rows<128 (bf16 fallback never wins)
#     scale_subblock_pruner     sub-quant-block BN only when the grid starves — bd/static
#                               batched
#     mx_2d_swap_scope_pruner   2D mx SWAP_AB rows only for E4M3-scale decode (BM=1,
#                               M<=16) — swap loses everywhere else (18-cell sweep)
#     packed_schedule_scope_pruner  PACKED_SCHEDULE rows only at BM>=128 (register relief
#                               is the whole win) — full-precision grouped
#     weight_only_dot_scaled_warps_pruner  non-WS dot_scaled only at 4 warps (the anchor
#                               lands on 2/8 and writes the basin off) — weight-only grouped
#     swizzled_scales_bm_pruner grouped mx swizzled arm pinned to BM=BN=128 (slab layout);
#                               affine arm keeps every BM/BN
#     swizzled_scale_config_pruner  swizzled-arm BK%128, BN<=128, GATE block pairs —
#                               mx 2D/batched
#     matched_memory_modes_pruner   mixed pointer/descriptor never wins a DENSE 2D GEMM —
#                               bd/static 2D (grouped keeps mixed: it wins there)
# Every pruner is a ``config_filter``: a per-config ``ok(config, args)`` predicate, an
# optional ``when(args)`` regime gate, and an empty-survivor policy (advisory guards fall
# back to the untouched grid; the BK-within-K correctness veto raises via ``on_empty`` —
# silence there means wrong results). ``shared`` holds the infrastructure;
# each family module its own guards.

from . import batched, dense, grouped, shared

__all__ = ["batched", "dense", "grouped", "shared"]
