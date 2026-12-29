// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kGroup = 16;
constexpr int kThreads = 256;
constexpr float kLoRatio = 0.2f;
constexpr float kFp4Max = 6.0f;
constexpr float kFp8Max = 448.0f;

__device__ float2 finite_bf16_pair(unsigned int bits) {
    // Drop non-finite elements from both the reduction and the residual.
    const auto lo = __ushort_as_bfloat16((bits & 0x7f80) == 0x7f80 ? 0 : bits);
    const auto hi = __ushort_as_bfloat16((bits >> 16 & 0x7f80) == 0x7f80 ? 0 : bits >> 16);
    return {__bfloat162float(lo), __bfloat162float(hi)};
}

__device__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__global__ void reduce_amax(const uint4* __restrict__ x, size_t count,
                            unsigned int* __restrict__ amax) {
    float peak = 0.0f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const uint4 v = x[i];
        const float2 a = finite_bf16_pair(v.x);
        const float2 b = finite_bf16_pair(v.y);
        const float2 c = finite_bf16_pair(v.z);
        const float2 d = finite_bf16_pair(v.w);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
    }

    __shared__ float peaks[kThreads / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    peak = warp_max(peak);
    if (lane == 0) peaks[warp] = peak;
    __syncthreads();
    if (warp == 0) {
        peak = warp_max(lane < kThreads / 32 ? peaks[lane] : 0.0f);
        if (lane == 0) atomicMax(amax, __float_as_uint(peak));
    }
}

__device__ uint8_t fp4_pair(float2 v, float inv) {
    return __nv_cvt_float2_to_fp4x2({v.x * inv, v.y * inv}, __NV_E2M1, cudaRoundNearest);
}

__device__ float2 unpack_fp4_pair(uint8_t packed) {
    return __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1)));
}

__device__ float unpack_scale(uint8_t scale) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(scale, __NV_E4M3)));
}

__global__ void quantize(
    const uint4* __restrict__ x, const unsigned int* __restrict__ amax,
    uint8_t* __restrict__ x_hi, uint8_t* __restrict__ sf_hi,
    uint8_t* __restrict__ x_lo, uint8_t* __restrict__ sf_lo,
    float* __restrict__ alpha, const float* __restrict__ weight_scale,
    int rows, int groups, int scale_groups, int tiles_per_row
) {
    const size_t row = blockIdx.x / tiles_per_row;
    const int group = (blockIdx.x % tiles_per_row) * blockDim.x + threadIdx.x;
    const float peak = __uint_as_float(*amax);
    // Normalize before taking residuals so even the largest finite BF16
    // values cannot overflow an intermediate FP32 subtraction.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float s2_hi = peak / (kFp4Max * kFp8Max);
        alpha[0] = s2_hi * *weight_scale;
        alpha[1] = (s2_hi * kLoRatio) * *weight_scale;
    }
    if (group >= scale_groups) return;

    // CUTLASS F8_128x4 stores four K groups for a tile of 128 rows.
    const size_t sf_offset = ((row / 128) * (scale_groups / 4) + group / 4) * 512
                           + (row % 32) * 16 + (row % 128) / 32 * 4 + group % 4;
    if (row >= rows || group >= groups) {
        sf_hi[sf_offset] = 0;
        sf_lo[sf_offset] = 0;
        return;
    }

    const size_t block = row * groups + group;
    const uint4 a = x[2 * block];
    const uint4 b = x[2 * block + 1];
    float2 v[8] = {
        finite_bf16_pair(a.x), finite_bf16_pair(a.y),
        finite_bf16_pair(a.z), finite_bf16_pair(a.w),
        finite_bf16_pair(b.x), finite_bf16_pair(b.y),
        finite_bf16_pair(b.z), finite_bf16_pair(b.w),
    };
    // A subnormal peak can overflow the reciprocal, but x / peak is bounded.
    const bool tiny_peak = peak > 0.0f && peak < 1e-35f;
    const float normalize = peak >= 1e-35f ? (kFp4Max * kFp8Max) / peak : 0.0f;
    float group_peak = 0.0f;
#pragma unroll
    for (auto& pair : v) {
        pair.x = tiny_peak ? (pair.x / peak) * (kFp4Max * kFp8Max) : pair.x * normalize;
        pair.y = tiny_peak ? (pair.y / peak) * (kFp4Max * kFp8Max) : pair.y * normalize;
        group_peak = fmaxf(group_peak, fmaxf(fabsf(pair.x), fabsf(pair.y)));
    }

    const uint8_t hi_scale = __nv_cvt_float_to_fp8(group_peak / kFp4Max, __NV_SATFINITE, __NV_E4M3);
    const float hi = unpack_scale(hi_scale);
    const float inv_hi = hi > 0.0f ? 1.0f / hi : 0.0f;
    float residual_peak = 0.0f;
    uint64_t hi_codes = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t code = fp4_pair(v[i], inv_hi);
        hi_codes |= uint64_t(code) << (8 * i);
        const float2 dequant = unpack_fp4_pair(code);
        v[i].x -= dequant.x * hi;
        v[i].y -= dequant.y * hi;
        residual_peak = fmaxf(residual_peak, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
    }

    const uint8_t lo_scale = __nv_cvt_float_to_fp8(
        residual_peak / (kFp4Max * kLoRatio), __NV_SATFINITE, __NV_E4M3);
    const float lo = unpack_scale(lo_scale) * kLoRatio;
    const float inv_lo = lo > 0.0f ? 1.0f / lo : 0.0f;
    uint64_t lo_codes = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        lo_codes |= uint64_t(fp4_pair(v[i], inv_lo)) << (8 * i);
    }

    reinterpret_cast<uint64_t*>(x_hi)[block] = hi_codes;
    reinterpret_cast<uint64_t*>(x_lo)[block] = lo_codes;
    sf_hi[sf_offset] = hi_scale;
    sf_lo[sf_offset] = lo_scale;
}

}  // namespace

extern "C" int muse_dual_nvfp4_quant(
    const void* x, void* amax, void* x_hi, void* sf_hi, void* x_lo, void* sf_lo,
    void* alpha, const void* weight_scale, int m, int k, cudaStream_t stream
) {
    if (m < 0 || k < 0 || k % kGroup != 0) return cudaErrorInvalidValue;
    if (m == 0 || k == 0) return cudaMemsetAsync(alpha, 0, 2 * sizeof(float), stream);

    const int groups = k / kGroup;
    const int scale_groups = (groups + 3) / 4 * 4;
    const int tiles_per_row = (scale_groups + kThreads - 1) / kThreads;
    const size_t padded_rows = (size_t(m) + 127) / 128 * 128;
    const size_t blocks = padded_rows * tiles_per_row;
    if (blocks > 0x7fffffff) return cudaErrorInvalidValue;

    auto status = cudaMemsetAsync(amax, 0, sizeof(unsigned int), stream);
    if (status != cudaSuccess) return status;
    const size_t vectors = size_t(m) * k / 8;
    const size_t reduce_blocks = (vectors + kThreads - 1) / kThreads;
    reduce_amax<<<reduce_blocks < 512 ? reduce_blocks : 512, kThreads, 0, stream>>>(
        static_cast<const uint4*>(x), vectors, static_cast<unsigned int*>(amax));
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    quantize<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint4*>(x), static_cast<const unsigned int*>(amax),
        static_cast<uint8_t*>(x_hi), static_cast<uint8_t*>(sf_hi),
        static_cast<uint8_t*>(x_lo), static_cast<uint8_t*>(sf_lo),
        static_cast<float*>(alpha), static_cast<const float*>(weight_scale),
        m, groups, scale_groups, tiles_per_row);
    return cudaGetLastError();
}
