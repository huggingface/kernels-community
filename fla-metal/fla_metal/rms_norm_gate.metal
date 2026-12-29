#include <metal_stdlib>
using namespace metal;

kernel void norm_gate(device const float *x, device const float *gate,
                      device const float *weight, device float *out,
                      constant uint &width, constant float &eps,
                      constant uint &silu, uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, offset = tid / 32 * width;
    float sum = 0;
    for (uint j=lane; j<width; j+=32) {
        float v = x[offset+j];
        sum += v*v;
    }
    float inv = rsqrt(simd_sum(sum)/width + eps);
    for (uint j=lane; j<width; j+=32) {
        float z = gate[offset+j];
        float activation = (silu ? z : 1.f)/(1.f+exp(-z));
        out[offset+j] = x[offset+j] * inv * weight[j] * activation;
    }
}
