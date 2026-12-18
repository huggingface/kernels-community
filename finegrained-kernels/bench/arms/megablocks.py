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
"""megablocks arm: the dropless-MoE BF16 reference (hub build)."""

import torch

from common import _mark_static, hubs

__all__ = ["megablocks_arm"]

# megablocks dropless-MoE (dMoE) — the hub build, NOT a local pip install: megablocks pins an
# older torch, so installing it from source downgrades the environment out from under every other
# arm. Loaded like the rest of the roster.


def megablocks_arm(cfg, grouped, hidden, idx, w, gu, gus, dn, dns, *_):
    """megablocks dropless-MoE: block-sparse grouped GEMM over the routed rows, its own
    permute/histogram/gather ops inside the timed call. Driven through
    ``ParallelDroplessMLP.forward(x, scores, expert_weights, top_experts)`` so the bench's OWN
    routing is used, matching every other arm — ``dMoE`` would run its internal router instead
    and measure a different problem.

    bf16 only: megablocks has no quantized path, so this is the unquantized MoE reference —
    compare it against ``deepgemm_bf16`` and the bf16 row, not against the quantized arms."""
    E, I2, H = gu.shape
    inter = I2 // 2
    args = hubs.megablocks.Arguments(
        hidden_size=H,
        ffn_hidden_size=inter,
        moe_num_experts=E,
        moe_top_k=cfg["top_k"],
        bf16=True,
        fp16=False,
        device=hidden.device,
        moe_capacity_factor=0,
        # sparse (stk block-sparse) is refused on triton >= 3.2; "grouped" is the grouped-GEMM
        # backend, which is the path megablocks actually recommends on current stacks anyway
        # sparse (stk block-sparse) is refused on triton >= 3.2; "grouped" is the grouped-GEMM
        # backend megablocks recommends on current stacks. mlp_type="glu" is required for SwiGLU
        # models — the default MLP is UNGATED and sizes w1 as [E*I, H], so a gate|up stack cannot
        # load into it.
        mlp_impl="grouped",
        mlp_type="glu",
        # forward returns (out, bias) unless this is off, and a tuple breaks the parity check
        return_bias=False,
        # megablocks defaults to tanh-approx GELU; the roster's models are SiLU, and the mismatch
        # reads as a plausible-looking 3.7e-2 parity rather than as an error
        activation_fn=torch.nn.functional.silu,
    )
    mlp = hubs.megablocks.ParallelDroplessMLP(args).to(hidden.device, torch.bfloat16)
    # the bench's gate|up is INTERLEAVED (gate at even rows, up at odd); megablocks wants the
    # [gate; up] halves, so de-interleave once, offline
    with torch.no_grad():
        # the GLU MLP holds gate and up as separate w1/v1 tensors: split the stacked halves
        gate, up = gu[..., :inter, :], gu[..., inter:, :]
        # every megablocks GLU buffer is [E*I, H]. gate/up already are (E, I, H), but the bench's
        # down is (E, H, I) — it must be TRANSPOSED, not reshaped: the element count matches either
        # way, so a bare reshape silently scrambles it (parity 1.4e+00, not a crash).
        for name, src in (("w1", gate), ("v1", up), ("w2", dn.transpose(1, 2))):
            buf = getattr(mlp.mlp, name, None)
            if buf is None:
                raise RuntimeError(f"megablocks GLU MLP has no {name}; API changed")
            if buf.numel() != src.numel():
                raise RuntimeError(
                    f"megablocks {name} wants {tuple(buf.shape)} ({buf.numel()} elems), "
                    f"source has {tuple(src.shape)} ({src.numel()})"
                )
            buf.copy_(src.contiguous().reshape(buf.shape).to(torch.bfloat16))
            _mark_static(buf)
    scores = torch.zeros(hidden.shape[0], E, device=hidden.device, dtype=torch.bfloat16)
    scores.scatter_(1, idx.long(), w.to(torch.bfloat16))
    # belt and braces: some builds still hand back (out, bias)

    def run():
        out = mlp(hidden, scores, w.to(torch.bfloat16), idx.long())
        return out[0] if isinstance(out, tuple) else out

    return run
