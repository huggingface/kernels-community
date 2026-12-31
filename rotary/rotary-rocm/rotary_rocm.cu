/******************************************************************************
 * Optimized ROCm / HIP rotary embedding kernel (including CDNA3 gfx942 & CDNA4 gfx950).
 * Uses 128-bit/64-bit vectorized loads & stores along contiguous rotary_dim
 * with a general ATen TensorIterator fallback for non-contiguous/high-rank views.
 ******************************************************************************/

#include <torch/all.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>

namespace {

struct alignas(16) Vec16 {
    uint32_t u[4];
};

struct alignas(8) Vec8 {
    uint32_t u[2];
};

template <typename T, int VEC>
struct VecStorage {
    using Type = std::conditional_t<
        sizeof(T) * VEC == 16,
        Vec16,
        std::conditional_t<sizeof(T) * VEC == 8, Vec8, uint32_t>>;
};

template <typename T>
struct VecStorage<T, 1> {
    using Type = T;
};

struct RotaryParams {
    int64_t sx1_0, sx1_1, sx1_2;
    int64_t sx2_0, sx2_1, sx2_2;
    int64_t sc_0, sc_1, sc_2;
    int64_t ss_0, ss_1, ss_2;
    int64_t so1_0, so1_1, so1_2;
    int64_t so2_0, so2_1, so2_2;
    uint32_t N1, N2;
    uint32_t total_rows;
    uint32_t D;
};

template <typename scalar_t, int VEC, bool CONJ>
__global__ __launch_bounds__(256) void rotary_vec_kernel(
    const scalar_t* x1,
    const scalar_t* x2,
    const scalar_t* cos_ptr,
    const scalar_t* sin_ptr,
    scalar_t* out1,
    scalar_t* out2,
    RotaryParams p,
    uint32_t threads_per_row_shift,
    uint32_t threads_per_row_mask) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_in_row = tid & threads_per_row_mask;
    const uint32_t row_in_block = tid >> threads_per_row_shift;
    const uint32_t rows_per_block = blockDim.x >> threads_per_row_shift;
    const uint32_t row = blockIdx.x * rows_per_block + row_in_block;

    if (row >= p.total_rows) {
        return;
    }

    const uint32_t i2 = row % p.N2;
    const uint32_t tmp = row / p.N2;
    const uint32_t i1 = tmp % p.N1;
    const uint32_t i0 = tmp / p.N1;

    const scalar_t* row_x1 = x1 + i0 * p.sx1_0 + i1 * p.sx1_1 + i2 * p.sx1_2;
    const scalar_t* row_x2 = x2 + i0 * p.sx2_0 + i1 * p.sx2_1 + i2 * p.sx2_2;
    const scalar_t* row_cos = cos_ptr + i0 * p.sc_0 + i1 * p.sc_1 + i2 * p.sc_2;
    const scalar_t* row_sin = sin_ptr + i0 * p.ss_0 + i1 * p.ss_1 + i2 * p.ss_2;
    scalar_t* row_o1 = out1 + i0 * p.so1_0 + i1 * p.so1_1 + i2 * p.so1_2;
    scalar_t* row_o2 = out2 + i0 * p.so2_0 + i1 * p.so2_1 + i2 * p.so2_2;

    using LoadT = typename VecStorage<scalar_t, VEC>::Type;
    const uint32_t num_vecs = p.D / VEC;
    const uint32_t step = threads_per_row_mask + 1;

    for (uint32_t v = lane_in_row; v < num_vecs; v += step) {
        const LoadT raw_x1 = reinterpret_cast<const LoadT*>(row_x1)[v];
        const LoadT raw_x2 = reinterpret_cast<const LoadT*>(row_x2)[v];
        const LoadT raw_cos = reinterpret_cast<const LoadT*>(row_cos)[v];
        const LoadT raw_sin = reinterpret_cast<const LoadT*>(row_sin)[v];

        scalar_t ex1[VEC], ex2[VEC], ecos[VEC], esin[VEC], eo1[VEC], eo2[VEC];
        __builtin_memcpy(ex1, &raw_x1, sizeof(LoadT));
        __builtin_memcpy(ex2, &raw_x2, sizeof(LoadT));
        __builtin_memcpy(ecos, &raw_cos, sizeof(LoadT));
        __builtin_memcpy(esin, &raw_sin, sizeof(LoadT));

        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const float fx1 = static_cast<float>(ex1[k]);
            const float fx2 = static_cast<float>(ex2[k]);
            const float fc = static_cast<float>(ecos[k]);
            const float fs = static_cast<float>(esin[k]);
            if constexpr (!CONJ) {
                eo1[k] = static_cast<scalar_t>(fx1 * fc - fx2 * fs);
                eo2[k] = static_cast<scalar_t>(fx1 * fs + fx2 * fc);
            } else {
                eo1[k] = static_cast<scalar_t>(fx1 * fc + fx2 * fs);
                eo2[k] = static_cast<scalar_t>(-fx1 * fs + fx2 * fc);
            }
        }

        LoadT raw_o1, raw_o2;
        __builtin_memcpy(&raw_o1, eo1, sizeof(LoadT));
        __builtin_memcpy(&raw_o2, eo2, sizeof(LoadT));
        reinterpret_cast<LoadT*>(row_o1)[v] = raw_o1;
        reinterpret_cast<LoadT*>(row_o2)[v] = raw_o2;
    }
}

inline bool safe_output_aliasing(
    const torch::Tensor& out,
    const torch::Tensor& matching_in,
    const torch::Tensor& other_in,
    const torch::Tensor& cos,
    const torch::Tensor& sin) {
    if (out.is_alias_of(cos) || out.is_alias_of(sin) || out.is_alias_of(other_in)) {
        // Check if out and other_in are disjoint slices of the same tensor (not expected for in/out)
        if (out.data_ptr() == other_in.data_ptr()) {
            return false;
        }
        return false;
    }
    if (out.is_alias_of(matching_in)) {
        return out.data_ptr() == matching_in.data_ptr() && out.strides() == matching_in.strides();
    }
    return true;
}

inline bool outputs_disjoint(const torch::Tensor& out1, const torch::Tensor& out2, size_t elem_size) {
    if (!out1.is_alias_of(out2)) {
        return true;
    }
    if (out1.strides() != out2.strides()) {
        return false;
    }
    const auto p1 = reinterpret_cast<uintptr_t>(out1.data_ptr());
    const auto p2 = reinterpret_cast<uintptr_t>(out2.data_ptr());
    const uintptr_t diff_bytes = (p1 > p2) ? (p1 - p2) : (p2 - p1);
    const uintptr_t row_bytes = static_cast<uintptr_t>(out1.size(-1)) * elem_size;
    if (diff_bytes < row_bytes || (diff_bytes % elem_size) != 0) {
        return false;
    }
    const int64_t diff_elems = static_cast<int64_t>(diff_bytes / elem_size);
    // Common case: out1 = out[..., :half], out2 = out[..., half:] with every outer stride >= 2 * half.
    for (int d = 0; d < out1.dim() - 1; ++d) {
        if (out1.size(d) > 1 && std::abs(out1.stride(d)) < diff_elems + out1.size(-1)) {
            return false;
        }
    }
    return true;
}

bool try_fast_rotary(
    const torch::Tensor& x1,
    const torch::Tensor& x2,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    torch::Tensor& out1,
    torch::Tensor& out2,
    bool conj) {
    const int ndim = x1.dim();
    if (ndim < 1 || ndim > 4 || cos.dim() < 1 || cos.dim() > ndim) {
        return false;
    }
    if (out1.sizes() != x1.sizes()) {
        return false;
    }
    if (x1.numel() == 0) {
        // Let TensorIterator validate broadcast shapes on empty tensors.
        return false;
    }

    const int64_t D = x1.size(-1);
    if (D <= 0 || D > (1LL << 30)) {
        return false;
    }

    // Validate broadcast compatibility of cos/sin against x1, requiring matching rotary_dim.
    const int cos_offset = ndim - cos.dim();
    if (cos.size(-1) != D) {
        return false;
    }
    for (int d = 0; d < ndim; ++d) {
        const int cd = d - cos_offset;
        const int64_t nc = (cd >= 0) ? cos.size(cd) : 1;
        if (nc != 1 && nc != x1.size(d)) {
            return false;
        }
    }

    if (D > 1) {
        if (x1.stride(-1) != 1 || x2.stride(-1) != 1 ||
            out1.stride(-1) != 1 || out2.stride(-1) != 1 ||
            cos.stride(-1) != 1 || sin.stride(-1) != 1) {
            return false;
        }
    }

    const size_t elem_size = x1.element_size();
    if (!safe_output_aliasing(out1, x1, x2, cos, sin) ||
        !safe_output_aliasing(out2, x2, x1, cos, sin) ||
        !outputs_disjoint(out1, out2, elem_size)) {
        return false;
    }

    // Left-pad outer dimensions (0..ndim-2) to 3 outer dimensions (N0, N1, N2).
    int64_t N[3] = {1, 1, 1};
    RotaryParams p{};
    int64_t sx1[3] = {0, 0, 0}, sx2[3] = {0, 0, 0};
    int64_t sc[3] = {0, 0, 0}, ss[3] = {0, 0, 0};
    int64_t so1[3] = {0, 0, 0}, so2[3] = {0, 0, 0};

    const int pad = 4 - ndim;
    for (int d = 0; d < ndim - 1; ++d) {
        const int slot = pad + d;
        const int64_t sz = x1.size(d);
        N[slot] = sz;
        if (sz > 1) {
            sx1[slot] = x1.stride(d);
            sx2[slot] = x2.stride(d);
            so1[slot] = out1.stride(d);
            so2[slot] = out2.stride(d);
        }
        const int cd = d - cos_offset;
        if (cd >= 0 && cos.size(cd) > 1) {
            sc[slot] = cos.stride(cd);
            ss[slot] = sin.stride(cd);
        }
    }

    const int64_t total_rows_64 = N[0] * N[1] * N[2];
    if (total_rows_64 <= 0 || total_rows_64 > static_cast<int64_t>(UINT32_MAX) ||
        N[1] > static_cast<int64_t>(UINT32_MAX) || N[2] > static_cast<int64_t>(UINT32_MAX)) {
        return false;
    }

    // Require non-negative strides cleanly representable without negative base offset issues
    for (int s = 0; s < 3; ++s) {
        if (sx1[s] < 0 || sx2[s] < 0 || sc[s] < 0 || ss[s] < 0 || so1[s] < 0 || so2[s] < 0) {
            return false;
        }
    }

    p.sx1_0 = sx1[0]; p.sx1_1 = sx1[1]; p.sx1_2 = sx1[2];
    p.sx2_0 = sx2[0]; p.sx2_1 = sx2[1]; p.sx2_2 = sx2[2];
    p.sc_0  = sc[0];  p.sc_1  = sc[1];  p.sc_2  = sc[2];
    p.ss_0  = ss[0];  p.ss_1  = ss[1];  p.ss_2  = ss[2];
    p.so1_0 = so1[0]; p.so1_1 = so1[1]; p.so1_2 = so1[2];
    p.so2_0 = so2[0]; p.so2_1 = so2[1]; p.so2_2 = so2[2];
    p.N1 = static_cast<uint32_t>(N[1]);
    p.N2 = static_cast<uint32_t>(N[2]);
    p.total_rows = static_cast<uint32_t>(total_rows_64);
    p.D = static_cast<uint32_t>(D);

    auto stream = at::cuda::getCurrentCUDAStream();

    auto is_aligned_for = [&](int vec) -> bool {
        if ((D % vec) != 0) {
            return false;
        }
        const uintptr_t align = static_cast<uintptr_t>(vec) * elem_size;
        const uintptr_t mask = align - 1;
        if (((reinterpret_cast<uintptr_t>(x1.data_ptr()) |
              reinterpret_cast<uintptr_t>(x2.data_ptr()) |
              reinterpret_cast<uintptr_t>(cos.data_ptr()) |
              reinterpret_cast<uintptr_t>(sin.data_ptr()) |
              reinterpret_cast<uintptr_t>(out1.data_ptr()) |
              reinterpret_cast<uintptr_t>(out2.data_ptr())) & mask) != 0) {
            return false;
        }
        for (int s = 0; s < 3; ++s) {
            if ((sx1[s] % vec) != 0 || (sx2[s] % vec) != 0 ||
                (sc[s] % vec) != 0 || (ss[s] % vec) != 0 ||
                (so1[s] % vec) != 0 || (so2[s] % vec) != 0) {
                return false;
            }
        }
        return true;
    };

    auto launch_with_vec = [&](auto scalar_tag, auto vec_tag, auto conj_tag) {
        using scalar_t = decltype(scalar_tag);
        constexpr int VEC = decltype(vec_tag)::value;
        constexpr bool CONJ = decltype(conj_tag)::value;

        const uint32_t num_vecs = p.D / VEC;
        uint32_t tpr_shift = 0;
        while ((1u << tpr_shift) < num_vecs && tpr_shift < 8) {
            ++tpr_shift;
        }
        const uint32_t tpr_mask = (1u << tpr_shift) - 1u;
        constexpr uint32_t BLOCK_THREADS = 256;
        const uint32_t rows_per_block = BLOCK_THREADS >> tpr_shift;
        const uint32_t grid_blocks = (p.total_rows + rows_per_block - 1u) / rows_per_block;

        rotary_vec_kernel<scalar_t, VEC, CONJ><<<grid_blocks, BLOCK_THREADS, 0, stream>>>(
            x1.data_ptr<scalar_t>(),
            x2.data_ptr<scalar_t>(),
            cos.data_ptr<scalar_t>(),
            sin.data_ptr<scalar_t>(),
            out1.data_ptr<scalar_t>(),
            out2.data_ptr<scalar_t>(),
            p,
            tpr_shift,
            tpr_mask);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x1.scalar_type(), "rotary_rocm_kernel", [&] {
        constexpr int VEC16 = 16 / sizeof(scalar_t);
        constexpr int VEC8 = (8 / sizeof(scalar_t) >= 1) ? (8 / sizeof(scalar_t)) : 1;

        auto dispatch_conj = [&](auto vec_tag) {
            if (!conj) {
                launch_with_vec(scalar_t{}, vec_tag, std::false_type{});
            } else {
                launch_with_vec(scalar_t{}, vec_tag, std::true_type{});
            }
        };

        if (VEC16 > 1 && is_aligned_for(VEC16)) {
            dispatch_conj(std::integral_constant<int, VEC16>{});
        } else if (VEC8 > 1 && is_aligned_for(VEC8)) {
            dispatch_conj(std::integral_constant<int, VEC8>{});
        } else {
            dispatch_conj(std::integral_constant<int, 1>{});
        }
    });

    return true;
}

}  // namespace

void _apply_rotary(torch::Tensor const &x1, torch::Tensor const &x2,
                   torch::Tensor const &cos, torch::Tensor const &sin,
                   torch::Tensor &out1, torch::Tensor &out2,
                   bool const conj) {
    if (try_fast_rotary(x1, x2, cos, sin, out1, out2, conj)) {
        return;
    }

    auto iter = at::TensorIteratorConfig()
        .add_output(out1)
        .add_output(out2)
        .add_input(x1)
        .add_input(x2)
        .add_input(cos)
        .add_input(sin)
        .check_all_same_dtype(false)
        .promote_inputs_to_common_dtype(false)
        .build();

    if (!conj) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x1.scalar_type(), "rotary_kernel", [&] {
            at::native::gpu_kernel_multiple_outputs(
                iter, [] GPU_LAMBDA (scalar_t x1, scalar_t x2, scalar_t cos,
                                    scalar_t sin) -> thrust::tuple<scalar_t, scalar_t> {
                scalar_t out1 = float(x1) * float(cos) - float(x2) * float(sin);
                scalar_t out2 = float(x1) * float(sin) + float(x2) * float(cos);
                return {out1, out2};
            });
        });
    } else {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x1.scalar_type(), "rotary_kernel", [&] {
            at::native::gpu_kernel_multiple_outputs(
                iter, [] GPU_LAMBDA (scalar_t x1, scalar_t x2, scalar_t cos,
                                    scalar_t sin) -> thrust::tuple<scalar_t, scalar_t> {
                scalar_t out1 = float(x1) * float(cos) + float(x2) * float(sin);
                scalar_t out2 = -float(x1) * float(sin) + float(x2) * float(cos);
                return {out1, out2};
            });
        });
    }
}
