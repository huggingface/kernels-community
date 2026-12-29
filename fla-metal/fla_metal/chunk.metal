#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

// Map grouped value heads while converting BTHK to chunk-major storage.
// One SIMD group normalizes one row. Padded rows contribute no update.
kernel void pack_qk(device const packed_float4 *qin, device const packed_float4 *kin,
                    device float4 *q, device float4 *k, constant uint &T,
                    constant uint &H, constant uint &HV, constant uint &normalize,
                    uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, row = tid / 32, length = (T+31)/32*32;
    uint bh = row / length, t = row % length;
    float4 x = 0, y = 0;
    if (t < T) {
        uint i = (((bh/HV)*T+t)*H+(bh%HV)/(HV/H))*32+lane;
        x = qin[i];
        y = kin[i];
        if (normalize) {
            x *= rsqrt(simd_sum(dot(x,x))+1e-6f);
            y *= rsqrt(simd_sum(dot(y,y))+1e-6f);
        }
    }
    q[tid] = x * rsqrt(128.f);
    k[tid] = y;
}

// Each threadgroup computes one chunk's K K^T or Q K^T.
kernel void gram(device float *q, device float *k, device float *gram_k,
                 device float *gram_q, uint group [[threadgroup_position_in_grid]]) {
    uint tile = group / 2;
    device float *left = group % 2 ? q : k;
    device float *out = group % 2 ? gram_q : gram_k;
    using matrix = tensor<device float, dextents<int,2>,tensor_inline>;
    matrix A(left + tile * 4096, dextents<int,2>(128,32));
    matrix B(k + tile * 4096, dextents<int,2>(128,32));
    matrix C(out + tile * 1024, dextents<int,2>(32,32));
    constexpr auto desc = matmul2d_descriptor(32,32,128,false,true);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(A,B,C);
}

// Solve each row of X (I + L) = I independently, from right to left.
// L_ij = beta_i * dot(k_i,k_j) * exp(prefix_i - prefix_j) for j < i.
kernel void solve(device const float *kk, device float *qk,
                  device const float *prefix, device const float *beta,
                  device float *inv_beta, uint tid [[thread_position_in_grid]]) {
    uint base = tid / 1024 * 1024;
    uint t = base / 32, r = tid / 32 % 32, j = tid % 32;
    float x = float(r == j);
    for (uint i = r; i > 0; --i) {
        float a = simd_shuffle(x, ushort(i));
        if (j < i) x -= a * kk[base + i*32 + j] * beta[t+i];
    }
    // Pairwise decay telescopes along every path through the triangular
    // inverse, so apply it once after substitution.
    float decay = j <= r ? exp(prefix[t+r] - prefix[t+j]) : 0.f;
    inv_beta[tid] = x * decay * beta[t+j];
    qk[tid] *= decay;
}

// One group owns 16 value columns for a complete sequence and head.
// Keep the cache in threadgroup memory across the sequential chunk scan.
kernel void scan(device float *q, device float *w, device float *u,
                 device float *qk, device float *kt, device float *factor,
                 device float *initial, device float *out, device float *last,
                 constant uint &n, constant uint &V,
                 uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
    uint bh = group / (V/16), d = (group % (V/16))*16;
    threadgroup float s[128*16], delta[32*16];
    using shared = tensor<threadgroup float, dextents<int,2>,tensor_inline>;
    using matrix = tensor<device float, dextents<int,2>,tensor_inline>;
    shared S(s,dextents<int,2>(16,128)), D(delta,dextents<int,2>(16,32));
    constexpr auto add = matmul2d_descriptor::mode::multiply_accumulate;
    matmul2d<matmul2d_descriptor(32,16,128,false,false), execution_simdgroups<4>> read;
    matmul2d<matmul2d_descriptor(32,16,32,false,false,false,add), execution_simdgroups<4>> mix;
    matmul2d<matmul2d_descriptor(128,16,32,true,false,false,add), execution_simdgroups<4>> update;
    for (uint j=lane;j<2048;j+=128)
        s[j]=initial[(bh*128+j/16)*V+d+j%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=bh*n;i<(bh+1)*n;++i) {
        matrix W(w+i*4096,dextents<int,2>(128,32));
        matrix Q(q+i*4096,dextents<int,2>(128,32));
        matrix K(kt+i*4096,dextents<int,2>(128,32));
        matrix A(qk+i*1024,dextents<int,2>(32,32));
        // Fuse the subtraction into the projection before storing delta.
        auto pred = read.get_destination_cooperative_tensor<decltype(W),decltype(S),float>();
        auto val = read.get_destination_cooperative_tensor<decltype(W),decltype(S),float>();
        matrix values(u+i*32*V+d,dextents<int,2>(16,32),array<int,2>{1,int(V)});
        val.load(values);
        read.run(W,S,pred);
        for (int j=0;j<pred.get_capacity();++j) pred[j]=val[j]-pred[j];
        pred.store(D);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate both output terms in one cooperative tensor.
        auto acc = read.get_destination_cooperative_tensor<decltype(Q),decltype(S),float>();
        read.run(Q,S,acc);
        mix.run(A,D,acc);
        matrix result(out+i*32*V+d,dextents<int,2>(16,32),array<int,2>{1,int(V)});
        acc.store(result);

        auto next = update.get_destination_cooperative_tensor<decltype(K),decltype(D),float>();
        next.load(S);
        for (int j=0;j<next.get_capacity();++j) next[j]*=factor[i];
        update.run(K,D,next);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        next.store(S);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j=lane;j<2048;j+=128)
        last[(bh*128+j/16)*V+d+j%16]=s[j];
}
