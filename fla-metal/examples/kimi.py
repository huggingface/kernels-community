"""Exercise KDA prefill and cache reuse without downloading a checkpoint."""

import argparse
from accelerate import dispatch_model
import kernels
import torch
from transformers import KimiLinearConfig, KimiLinearForCausalLM
from transformers.integrations.hub_kernels import kernelize
from mapping import mapping

parser = argparse.ArgumentParser()
parser.add_argument("--mixed", action="store_true")
args = parser.parse_args()
torch.manual_seed(42)
config = KimiLinearConfig(
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    vocab_size=512,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    linear_num_heads=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    layer_types=["linear_attention", "full_attention"],
    mlp_layer_types=["dense"] * 2,
    kv_lora_rank=64,
    q_lora_rank=64,
)
model = KimiLinearForCausalLM(config).eval()
if args.mixed:
    model = dispatch_model(
        model,
        device_map={
            "model.embed_tokens": "mps",
            "model.layers.0": "cpu",
            "model.layers.1": "mps",
            "model.norm": "mps",
            "lm_head": "mps",
        },
    )
    print(
        model.hf_device_map,
        "KDA norm weight",
        model.model.layers[0].self_attn.o_norm.weight.device,
    )
else:
    model.to("mps")
ids = torch.randint(0, 512, (2, 130), device="mps")


@torch.inference_mode()
def run():
    result = model(ids[:, :-1], use_cache=True)
    return result.logits, model(ids[:, -1:], cache=result.cache, use_cache=True).logits


ref = run()
with kernels.use_kernel_mapping(mapping(), inherit_mapping=False):
    kernelize(model, mode=kernels.Mode.INFERENCE | kernels.Mode.TORCH_COMPILE)
    installed = kernels.get_kernelized_layers(model)
    print("Installed KDA prefill, decode and RMSNormGated")
    assert len(installed.funcs) == 2 and len(installed.layers) == 1
    for x, y in zip(run(), ref):
        print("Max logit error", (x - y).abs().max().item())
        torch.testing.assert_close(x, y, atol=1e-4, rtol=1e-4)
    if not args.mixed:
        model.requires_grad_(False)
        expected = model(ids, use_cache=False).logits
        compiled = torch.compile(model, fullgraph=True)
        actual = compiled(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
