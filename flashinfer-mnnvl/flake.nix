{
  description = "Flake for FlashInfer MNNVL (Multi-Node NVLink) all-reduce kernels";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./src;
    };
}
