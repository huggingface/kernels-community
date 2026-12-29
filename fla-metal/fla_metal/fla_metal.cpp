#include "common.h"
#include "torch_binding.h"
#include <cstring>

namespace fla {
namespace {
using at::Tensor;
using Result = std::tuple<Tensor, Tensor>;

Tensor fp32(const Tensor &x) {
  TORCH_CHECK(x.is_mps() && x.is_floating_point() && x.numel() <= UINT32_MAX,
              "Expected floating MPS tensor with 32-bit indexing");
  return x.to(at::kFloat).contiguous();
}

// TensorOps handles full 32-token tiles. Zero beta and log decay make
// padded positions neutral to the final recurrent state.
Result prefill(const Tensor &query, const Tensor &key, const Tensor &value,
               const Tensor &g, const Tensor &beta, const Tensor &initial,
               bool normalize) {
  const auto b = query.size(0), t = query.size(1), h = query.size(2);
  const auto hv = value.size(2), v = value.size(3), n = (t + 31) / 32;
  const auto tiles = b * hv * n;
  TORCH_CHECK(tiles * 32 * std::max<int64_t>(128, v) <= UINT32_MAX,
              "Chunk workspace exceeds 32-bit indexing");
  auto pack = [&](const Tensor &x) {
    auto y = x.transpose(1, 2);
    if (t % 32)
      y = at::constant_pad_nd(y, {0, 0, 0, n * 32 - t}, 0);
    return y.contiguous().view({b * hv, n, 32, -1});
  };
  auto q = at::empty({b * hv, n, 32, 128}, query.options());
  auto k = at::empty_like(q);
  encode("pack_qk", q.numel() / 4, {query, key, q, k}, {t, h, hv, normalize});
  auto values = pack(value);
  auto prefix = pack(g.unsqueeze(-1)).cumsum(2).contiguous();
  auto weights = pack(beta.unsqueeze(-1));
  auto kk = at::empty({b * hv, n, 32, 32}, q.options());
  auto qk = at::empty_like(kk);
  auto transform = at::empty_like(kk);
  encode("gram", tiles * 256, {q, k, kk, qk}, {});
  encode("solve", kk.numel(), {kk, qk, prefix, weights, transform}, {});
  auto decay = prefix.exp();
  auto u = at::matmul(transform, values).contiguous();
  auto w = at::matmul(transform, k * decay).contiguous();
  auto tail = prefix.narrow(2, 31, 1);
  auto out = at::empty_like(values);
  auto last = at::empty(initial.sizes(), initial.options());
  encode("scan", b * hv * (v / 16) * 128,
         {q * decay, w, u, qk, k * (tail - prefix).exp(),
          tail.exp().contiguous(), initial, out, last},
         {n, v});
  return {
      out.view({b, hv, n * 32, v}).transpose(1, 2).narrow(1, 0, t).contiguous(),
      last};
}
} // namespace

Result delta(const Tensor &query, const Tensor &key, const Tensor &value,
             const Tensor &g, const Tensor &beta, const Tensor &initial,
             bool normalize, bool tensorops) {
  TORCH_CHECK(query.dim() == 4 && query.numel() &&
                  key.sizes() == query.sizes() && value.dim() == 4 &&
                  value.numel(),
              "Expected dense [B,T,H,D] inputs");
  const auto b = query.size(0), t = query.size(1), h = query.size(2),
             k = query.size(3);
  const auto hv = value.size(2), v = value.size(3);
  TORCH_CHECK(value.size(0) == b && value.size(1) == t && hv % h == 0 &&
                  v % 4 == 0 && k % 32 == 0 && k <= 128,
              "Invalid attention dimensions");
  const bool kda = g.dim() == 4;
  TORCH_CHECK(beta.sizes() == at::IntArrayRef({b, t, hv}) &&
                  (kda ? g.sizes() == at::IntArrayRef({b, t, hv, k})
                       : g.sizes() == beta.sizes()) &&
                  initial.sizes() == at::IntArrayRef({b, hv, k, v}),
              "Invalid gates or cache");
  if (tensorops) {
    TORCH_CHECK(!kda && k == 128 && v % 16 == 0,
                "Invalid TensorOps configuration");
    auto [out, last] = prefill(fp32(query), fp32(key), fp32(value), fp32(g),
                               fp32(beta), fp32(initial), normalize);
    return {out.to(query.scalar_type()), last};
  }
  auto opts = query.options().dtype(at::kFloat);
  auto out = at::empty(value.sizes(), opts);
  auto last = at::empty(initial.sizes(), opts);
  const auto name = "gdn_" + std::to_string(k);
  encode(name.c_str(), b * hv * (v / 4) * 32,
         {fp32(query), fp32(key), fp32(value), fp32(g), fp32(beta),
          fp32(initial), out, last},
         {t, h, hv, v / 4, normalize, kda});
  return {out.to(query.scalar_type()), last};
}

Tensor norm_gate(const Tensor &x, const Tensor &gate, const Tensor &weight,
                 double eps, bool silu) {
  TORCH_CHECK(x.dim() > 0 && x.numel() && gate.sizes() == x.sizes() &&
                  weight.dim() == 1 && weight.size(0) == x.size(-1),
              "Invalid gated RMSNorm inputs");
  auto out = at::empty(x.sizes(), x.options().dtype(at::kFloat));
  float epsilon = eps;
  uint32_t bits;
  std::memcpy(&bits, &epsilon, sizeof(bits));
  encode("norm_gate", x.numel() / x.size(-1) * 32,
         {fp32(x), fp32(gate), fp32(weight), out}, {x.size(-1), bits, silu});
  return out.to(x.scalar_type());
}
} // namespace fla
