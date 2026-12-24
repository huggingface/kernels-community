from kernels.benchmarks import SiluAndMulBenchmark


class SiluWorkloads(SiluAndMulBenchmark):
    """Qwen3 MLP widths from the shared suite plus Qwen3.5-27B."""

    def _setup(self, tokens, intermediate_size, model):
        super()._setup(tokens, intermediate_size, model)
        self.params.update(
            batch=1,
            seq_len=tokens,
            intermediate_size=intermediate_size,
            phase="decode" if tokens == 1 else "prefill",
        )

    # Qwen/Qwen3.5-27B, text_config.intermediate_size
    def setup_qwen3_5_27b_decode(self):
        self._setup(1, 17408, "Qwen3.5-27B")

    def benchmark_qwen3_5_27b_decode(self):
        self._run()

    def verify_qwen3_5_27b_decode(self):
        return self._reference()

    def setup_qwen3_5_27b_prefill(self):
        self._setup(2048, 17408, "Qwen3.5-27B")

    def benchmark_qwen3_5_27b_prefill(self):
        self._run()

    def verify_qwen3_5_27b_prefill(self):
        return self._reference()


class SiluWorkloadsGraph(SiluWorkloads):
    cuda_graph = True
