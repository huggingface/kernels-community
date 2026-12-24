import torch

from kernels.benchmark import Benchmark


class PagedAttentionBenchmark(Benchmark):
    seed = 42

    def _setup(self, model, lengths, heads, kv_heads, head_dim, *, blocks=None):
        batch = len(lengths)
        self.block_size = 16
        self.max_seq_len = max(lengths)
        self.kv_heads = kv_heads
        self.scale = head_dim**-0.5
        self.params = dict(
            phase="decode",
            batch=batch,
            seq_len=1,
            context_lengths=lengths,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            block_size=self.block_size,
            dtype="float16",
        )
        if model:
            self.params["model"] = model

        pages = (self.max_seq_len + self.block_size - 1) // self.block_size
        num_blocks = blocks or batch * pages
        kw = dict(device=self.device, dtype=torch.float16)
        self.query = torch.randn(batch, heads, head_dim, **kw)
        # The kernel stores keys in 16-byte vectors.
        x = 16 // self.query.element_size()
        self.key_cache = torch.randn(
            num_blocks, kv_heads, head_dim // x, self.block_size, x, **kw
        )
        self.value_cache = torch.randn(
            num_blocks, kv_heads, head_dim, self.block_size, **kw
        )
        indices = dict(device=self.device, dtype=torch.int32)
        if blocks is None:
            # Each request owns distinct, non-contiguous cache pages.
            self.block_tables = torch.randperm(num_blocks, **indices).view(batch, pages)
        else:
            # Original synthetic workloads allow shared pages.
            self.block_tables = torch.randint(0, num_blocks, (batch, pages), **indices)
        self.seq_lens = torch.tensor(lengths, **indices)
        self.k_scale = torch.tensor(1.0, device=self.device)
        self.v_scale = torch.tensor(1.0, device=self.device)
        self.out = torch.empty_like(self.query)

    def _run(self):
        self.kernel.paged_attention_v1(
            self.out,
            self.query,
            self.key_cache,
            self.value_cache,
            num_kv_heads=self.kv_heads,
            scale=self.scale,
            block_tables=self.block_tables,
            seq_lens=self.seq_lens,
            block_size=self.block_size,
            max_seq_len=self.max_seq_len,
            alibi_slopes=None,
            kv_cache_dtype="auto",
            k_scale=self.k_scale,
            v_scale=self.v_scale,
        )

    def _reference(self):
        batch, heads, dim = self.query.shape
        pos = torch.arange(self.max_seq_len, device=self.device)
        pages = self.block_tables[:, pos // self.block_size]
        offsets = pos % self.block_size
        keys = self.key_cache[pages, :, :, offsets, :].reshape(
            batch, self.max_seq_len, self.kv_heads, dim
        )
        values = self.value_cache[pages, :, :, offsets]
        # Group query heads sharing a KV head instead of expanding the cache.
        q = self.query.view(batch, self.kv_heads, heads // self.kv_heads, dim)
        scores = (q @ keys.permute(0, 2, 3, 1)).float() * self.scale
        mask = pos >= self.seq_lens[:, None]
        scores.masked_fill_(mask[:, None, None], -torch.inf)
        weights = scores.softmax(dim=-1).to(values.dtype)
        return (weights @ values.transpose(1, 2)).reshape_as(self.query)

    def setup_base(self):
        self._setup(None, [64, 96, 48, 128], 8, 8, 64, blocks=64)

    def setup_large(self):
        # Keep cache lengths identical across GPUs. A CUDA RNG seed alone
        # does not guarantee the same draws on devices with different SM counts.
        lengths = [
            64,
            425,
            96,
            512,
            207,
            310,
            131,
            287,
            470,
            175,
            381,
            96,
            252,
            338,
            413,
            194,
        ]
        self._setup(None, lengths, 32, 32, 128, blocks=256)

    def setup_qwen3_0_6b(self):
        self._setup("Qwen3-0.6B", [512], 16, 8, 128)

    def setup_qwen3_8b(self):
        self._setup("Qwen3-8B", [512, 1024, 1536, 2048], 32, 8, 128)

    def setup_qwen3_32b(self):
        self._setup("Qwen3-32B", [2048, 4096], 64, 8, 128)

    benchmark_base = benchmark_large = _run
    verify_base = verify_large = _reference
    benchmark_qwen3_0_6b = benchmark_qwen3_8b = benchmark_qwen3_32b = _run
    verify_qwen3_0_6b = verify_qwen3_8b = verify_qwen3_32b = _reference
