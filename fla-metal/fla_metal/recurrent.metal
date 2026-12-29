#include <metal_stdlib>
using namespace metal;

// One SIMD group owns four adjacent columns of the [key, value] state. Keep it
// in registers across tokens. Four keys per lane cover Qwen's K=128.
template <uint KEY_WIDTH>
kernel void gdn(device const float *q, device const float *k,
                device const packed_float4 *v, device const float *g,
                device const float *beta, device const packed_float4 *initial,
                device float4 *out, device float4 *final_state,
                constant uint &T, constant uint &H, constant uint &HV,
                constant uint &V, constant uint &normalize, constant uint &kda,
                uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, col = tid / 32;
    uint bh = col / V, d = col % V, b = bh / HV, h = bh % HV;
    constexpr uint count = KEY_WIDTH / 32;
    uint s = (bh * KEY_WIDTH + lane * count) * V + d;
    float4 state[4];
    for (uint i = 0; i < count; ++i) state[i] = initial[s + i * V];
    for (uint t = 0; t < T; ++t) {
        uint token = b * T + t;
        uint a = token * HV + h;
        uint row = (token * H + h / (HV / H)) * KEY_WIDTH + lane * count;
        float4 x = 0, y = 0;
        for (uint i = 0; i < count; ++i) {
            x[i] = q[row+i];
            y[i] = k[row+i];
        }
        if (normalize) {
            x *= rsqrt(simd_sum(dot(x,x)) + 1e-6f);
            y *= rsqrt(simd_sum(dot(y,y)) + 1e-6f);
        }
        float decay = kda ? 1.f : exp(g[a]);
        float4 predicted = 0;
        for (uint i = 0; i < count; ++i) {
            state[i] *= kda ? exp(g[a*KEY_WIDTH + lane*count + i]) : decay;
            predicted += state[i] * y[i];
        }
        float4 delta = (float4(v[a * V + d]) - simd_sum(predicted)) * beta[a];
        float4 acc = 0;
        for (uint i = 0; i < count; ++i) {
            state[i] += y[i] * delta;
            acc += state[i] * x[i];
        }
        float4 result = simd_sum(acc) * rsqrt(float(KEY_WIDTH));
        if (lane == 0) out[a * V + d] = result;
    }
    for (uint i = 0; i < count; ++i) final_state[s + i * V] = state[i];
}

#define INSTANTIATE(K) \
    template [[host_name("gdn_" #K)]] kernel void gdn<K>(device const float *, device const float *, \
                device const packed_float4 *, device const float *, \
                device const float *, device const packed_float4 *, \
                device float4 *, device float4 *, \
                constant uint &, constant uint &, constant uint &, \
                constant uint &, constant uint &, constant uint &, uint);

INSTANTIATE(32)
INSTANTIATE(64)
INSTANTIATE(96)
INSTANTIATE(128)
