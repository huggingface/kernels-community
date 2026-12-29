from statistics import median
from time import perf_counter

import kernels
from mapping import mapping
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from transformers.integrations.hub_kernels import kernelize

model_id = "Qwen/Qwen3.5-0.8B"
tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
model = Qwen3_5ForCausalLM.from_pretrained(
    model_id, dtype=torch.float32, local_files_only=True, device_map="auto"
).eval()
ids = tokenizer(
    "This is a geography question about European countries. " * 210
    + "The capital of France is",
    return_tensors="pt",
).input_ids.to(model.get_input_embeddings().weight.device)


@torch.inference_mode()
def run():
    torch.mps.synchronize()
    start = perf_counter()
    result = model.generate(
        ids,
        max_new_tokens=12,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True,
    )
    torch.mps.synchronize()
    elapsed = perf_counter() - start
    return result.sequences.cpu(), torch.stack(result.logits).cpu(), elapsed


def benchmark(label):
    run()
    times = []
    for _ in range(7):
        ids_out, logits, elapsed = run()
        times.append(elapsed)
    print(
        f"{label}: {median(times) * 1000:.1f} ms median",
        repr(tokenizer.decode(ids_out[0, ids.shape[1] :])),
    )
    return ids_out, logits


print("Prompt length", ids.size(1))
ref = benchmark("Torch")
print(model.device, getattr(model, "hf_device_map", None))
local_mapping = mapping(tensorops=True)
with kernels.use_kernel_mapping(local_mapping, inherit_mapping=False):
    kernelize(model, mode=kernels.Mode.INFERENCE)
    funcs = kernels.get_kernelized_layers(model).funcs
    expected = {
        (path, name)
        for path, layer in model.named_modules()
        if path.endswith(".linear_attn")
        for name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
    }
    assert expected and set(funcs) == expected
    print(f"Installed both Metal hooks in {len(expected) // 2} layers")
    assert len(kernels.get_kernelized_layers(model).layers) == len(expected) // 2
    actual = benchmark("Metal")
    print("Max absolute logit difference", (ref[1] - actual[1]).abs().max().item())
    assert torch.equal(ref[0], actual[0])
    torch.testing.assert_close(ref[1], actual[1], atol=1e-3, rtol=1e-4)
