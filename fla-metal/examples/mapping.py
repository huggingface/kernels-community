import kernels


def mapping(tensorops=False):
    layers = {
        "chunk_gated_delta_rule": "tensorops_gated_delta_rule"
        if tensorops
        else "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule": "recurrent_gated_delta_rule",
        "chunk_kda": "chunk_kimi_delta_attention",
        "fused_recurrent_kda": "recurrent_kimi_delta_attention",
        "RMSNormGated": "FusedRMSNormGated",
    }
    return {
        name: {
            "mps": {
                mode: kernels.LayerRepository(
                    "kernels-community/fla-metal", version=1, layer_name=layer
                )
                for mode in (
                    kernels.Mode.INFERENCE,
                    kernels.Mode.INFERENCE | kernels.Mode.TORCH_COMPILE,
                )
            }
        }
        for name, layer in layers.items()
    }
