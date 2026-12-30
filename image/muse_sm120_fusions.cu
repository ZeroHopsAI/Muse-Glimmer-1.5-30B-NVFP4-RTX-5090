// SM120 bit-faithful fused kernels for Muse Glimmer 1.5:
// 1. 416-thread (13-warp, 3 CTAs/SM) 100%-coalesced fused sandwich GemmaRMSNorm
//    + residual add (+ optional NVFP4 activation quantization matching
//    vllm._custom_ops.scaled_fp4_quant with 128x4 swizzled FP8 scales).
// 2. bf16x2-coalesced fused weightless QK-norm + NeoX RoPE (+ optional BF16
//    paged KV cache insert into BLNHC layout).
//
// The fused norm and inline rank-one projection draw on tu95/pico-thor
// (MIT), muse/kernels.cu and muse/abliterate.hpp.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace muse_fusions {

union alignas(16) Bf16x8 {
    uint4 raw;
    __nv_bfloat16 v[8];
};

union alignas(4) Bf16x2 {
    uint32_t raw;
    __nv_bfloat16 v[2];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint8_t pack_fp4x2_rn(float a, float b) {
    uint32_t out = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "mov.b32 %0, {byte0, 0, 0, 0};\n"
        "}\n"
        : "=r"(out)
        : "f"(a), "f"(b));
#endif
    return static_cast<uint8_t>(out & 0xffu);
}

__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint8_t float_to_e4m3_rn(float val) {
    __nv_fp8_e4m3 fp8 = __nv_fp8_e4m3(val);
    return *reinterpret_cast<const uint8_t*>(&fp8);
}

__device__ __forceinline__ float e4m3_to_float(uint8_t bits) {
    __nv_fp8_e4m3 fp8;
    *reinterpret_cast<uint8_t*>(&fp8) = bits;
    return static_cast<float>(fp8);
}

__device__ __forceinline__ int64_t swizzled_sf_offset(int row, int blk_k) {
    constexpr int K_TILES = 416 / 4;  // 104
    const int m_tile = row >> 7;
    const int m_inner = row & 127;
    const int m_grp = m_inner >> 5;
    const int m_row = m_inner & 31;
    const int k_tile = blk_k >> 2;
    const int k_inner = blk_k & 3;
    return ((static_cast<int64_t>(m_tile) * K_TILES + k_tile) * 32 + m_row) * 16 +
           m_grp * 4 + k_inner;
}

// 416 threads = 13 warps (3 CTAs/SM on SM120).
// Warp w in [0, 12] owns 512 elements [w*512 .. w*512+511]:
//   - Half 0: lane l owns [w*512 + l*8 .. +7]       (100% coalesced 128-bit load)
//   - Half 1: lane l owns [w*512 + 256 + l*8 .. +7] (100% coalesced 128-bit load)
// Adjacent lanes (2k, 2k+1) form one exact 16-element NVFP4 block in each half.
// When DO_FP4_QUANT is true, gridDim.x = round_up(num_tokens, 128) so padding rows
// zero their swizzled scale entries in-kernel without a separate cudaMemset.
template <bool DO_FP4_QUANT, bool DO_GLP = false>
__global__ void __launch_bounds__(416, 3)
muse_sandwich_gemma_rmsnorm_6656_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ bf16_out,
    uint8_t* __restrict__ fp4_out,
    uint8_t* __restrict__ sf_out,
    const float* __restrict__ input_global_scale_inv,
    const float* __restrict__ direction,
    const float* __restrict__ dir_scale,
    const float* __restrict__ token_alpha,
    int num_tokens,
    float eps1,
    float eps2) {
    constexpr int H = 6656;
    constexpr int NUM_WARPS = 13;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (row >= num_tokens) {
        if constexpr (DO_FP4_QUANT) {
            if ((lane_id & 1) == 0) {
                const int blk0 = warp_id * 32 + (lane_id >> 1);
                const int blk1 = blk0 + 16;
                sf_out[swizzled_sf_offset(row, blk0)] = 0;
                sf_out[swizzled_sf_offset(row, blk1)] = 0;
            }
        }
        return;
    }

    const int col0 = warp_id * 512 + lane_id * 8;
    const int col1 = col0 + 256;
    const int64_t row_base = static_cast<int64_t>(row) * H;

    __shared__ float smem_warp[NUM_WARPS];
    __shared__ float smem_inv_rms;

    Bf16x8 x0, x1;
    x0.raw = *reinterpret_cast<const uint4*>(x_in + row_base + col0);
    x1.raw = *reinterpret_cast<const uint4*>(x_in + row_base + col1);

    float sq1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = __bfloat162float(x0.v[i]);
        float b = __bfloat162float(x1.v[i]);
        sq1 = fmaf(a, a, sq1);
        sq1 = fmaf(b, b, sq1);
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane_id == 0) smem_warp[warp_id] = sq1;
    __syncthreads();

    if (warp_id == 0) {
        float total1 = (lane_id < NUM_WARPS) ? smem_warp[lane_id] : 0.0f;
        total1 = warp_reduce_sum(total1);
        if (lane_id == 0) {
            smem_inv_rms = rsqrtf(total1 * (1.0f / static_cast<float>(H)) + eps1);
        }
    }
    __syncthreads();
    const float inv_rms1 = smem_inv_rms;

    Bf16x8 r0, r1, w1_0, w1_1;
    r0.raw = *reinterpret_cast<const uint4*>(res_in + row_base + col0);
    r1.raw = *reinterpret_cast<const uint4*>(res_in + row_base + col1);
    w1_0.raw = *reinterpret_cast<const uint4*>(w1 + col0);
    w1_1.raw = *reinterpret_cast<const uint4*>(w1 + col1);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat16 h0 = __float2bfloat16(
            __bfloat162float(x0.v[i]) * inv_rms1 * (1.0f + __bfloat162float(w1_0.v[i])));
        r0.v[i] = __hadd(r0.v[i], h0);

        __nv_bfloat16 h1 = __float2bfloat16(
            __bfloat162float(x1.v[i]) * inv_rms1 * (1.0f + __bfloat162float(w1_1.v[i])));
        r1.v[i] = __hadd(r1.v[i], h1);
    }

    if constexpr (DO_GLP) {
        const float alpha = token_alpha[row];
        const float scale = dir_scale[0];
        // Uniform across the CTA. Skipped rows retain the original BF16 bits.
        if (alpha != 0.0f && scale != 0.0f) {
            __shared__ float smem_coeff;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(__bfloat162float(r0.v[i]), direction[col0 + i], dot);
                dot = fmaf(__bfloat162float(r1.v[i]), direction[col1 + i], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane_id == 0) smem_warp[warp_id] = dot;
            __syncthreads();
            if (warp_id == 0) {
                float partial = lane_id < NUM_WARPS ? smem_warp[lane_id] : 0.0f;
                float total = warp_reduce_sum(partial);
                if (lane_id == 0) smem_coeff = (total * scale) * alpha;
            }
            __syncthreads();
            const float coeff = smem_coeff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // Match eager GLP's separately rounded FP32 multiply and subtract.
                r0.v[i] = __float2bfloat16(__fsub_rn(
                    __bfloat162float(r0.v[i]), __fmul_rn(coeff, direction[col0 + i])));
                r1.v[i] = __float2bfloat16(__fsub_rn(
                    __bfloat162float(r1.v[i]), __fmul_rn(coeff, direction[col1 + i])));
            }
        }
    }

    *reinterpret_cast<uint4*>(res_out + row_base + col0) = r0.raw;
    *reinterpret_cast<uint4*>(res_out + row_base + col1) = r1.raw;

    if constexpr (!DO_FP4_QUANT) {
        if (bf16_out == nullptr) return;  // Last layer on this pipeline stage.
    }

    float sq2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float rf0 = __bfloat162float(r0.v[i]);
        const float rf1 = __bfloat162float(r1.v[i]);
        sq2 = fmaf(rf0, rf0, sq2);
        sq2 = fmaf(rf1, rf1, sq2);
    }
    sq2 = warp_reduce_sum(sq2);
    if (lane_id == 0) smem_warp[warp_id] = sq2;
    __syncthreads();

    if (warp_id == 0) {
        float total2 = (lane_id < NUM_WARPS) ? smem_warp[lane_id] : 0.0f;
        total2 = warp_reduce_sum(total2);
        if (lane_id == 0) {
            smem_inv_rms = rsqrtf(total2 * (1.0f / static_cast<float>(H)) + eps2);
        }
    }
    __syncthreads();
    const float inv_rms2 = smem_inv_rms;

    Bf16x8 w2_0, w2_1;
    w2_0.raw = *reinterpret_cast<const uint4*>(w2 + col0);
    w2_1.raw = *reinterpret_cast<const uint4*>(w2 + col1);

    if constexpr (!DO_FP4_QUANT) {
        Bf16x8 out0, out1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out0.v[i] = __float2bfloat16(
                __bfloat162float(r0.v[i]) * inv_rms2 * (1.0f + __bfloat162float(w2_0.v[i])));
            out1.v[i] = __float2bfloat16(
                __bfloat162float(r1.v[i]) * inv_rms2 * (1.0f + __bfloat162float(w2_1.v[i])));
        }
        *reinterpret_cast<uint4*>(bf16_out + row_base + col0) = out0.raw;
        *reinterpret_cast<uint4*>(bf16_out + row_base + col1) = out1.raw;
    } else {
        const float sf_scale = input_global_scale_inv[0];
        const float rcp_sf_scale = rcp_approx_ftz(sf_scale);
        const float rcp_6 = rcp_approx_ftz(6.0f);
        uint8_t* fp4_row = fp4_out + static_cast<int64_t>(row) * (H / 2);

        // Half 0
        float of0[8];
        float amax0 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat16 b = __float2bfloat16(
                __bfloat162float(r0.v[i]) * inv_rms2 * (1.0f + __bfloat162float(w2_0.v[i])));
            float f = __bfloat162float(b);
            of0[i] = f;
            amax0 = fmaxf(amax0, fabsf(f));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1));
        uint8_t sf_u8_0 = float_to_e4m3_rn(sf_scale * (amax0 * rcp_6));
        float sf_f32_0 = e4m3_to_float(sf_u8_0);
        float out_scale0 = (sf_f32_0 != 0.0f) ? rcp_approx_ftz(sf_f32_0 * rcp_sf_scale) : 0.0f;
        uint32_t packed0 = 0;
        uint8_t* pb0 = reinterpret_cast<uint8_t*>(&packed0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pb0[i] = pack_fp4x2_rn(of0[2 * i] * out_scale0, of0[2 * i + 1] * out_scale0);
        }
        *reinterpret_cast<uint32_t*>(fp4_row + (col0 >> 1)) = packed0;

        // Half 1
        float of1[8];
        float amax1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat16 b = __float2bfloat16(
                __bfloat162float(r1.v[i]) * inv_rms2 * (1.0f + __bfloat162float(w2_1.v[i])));
            float f = __bfloat162float(b);
            of1[i] = f;
            amax1 = fmaxf(amax1, fabsf(f));
        }
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1));
        uint8_t sf_u8_1 = float_to_e4m3_rn(sf_scale * (amax1 * rcp_6));
        float sf_f32_1 = e4m3_to_float(sf_u8_1);
        float out_scale1 = (sf_f32_1 != 0.0f) ? rcp_approx_ftz(sf_f32_1 * rcp_sf_scale) : 0.0f;
        uint32_t packed1 = 0;
        uint8_t* pb1 = reinterpret_cast<uint8_t*>(&packed1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pb1[i] = pack_fp4x2_rn(of1[2 * i] * out_scale1, of1[2 * i + 1] * out_scale1);
        }
        *reinterpret_cast<uint32_t*>(fp4_row + (col1 >> 1)) = packed1;

        if ((lane_id & 1) == 0) {
            const int blk0 = warp_id * 32 + (lane_id >> 1);
            sf_out[swizzled_sf_offset(row, blk0)] = sf_u8_0;
            sf_out[swizzled_sf_offset(row, blk0 + 16)] = sf_u8_1;
        }
    }
}

// bf16x2-coalesced fused weightless QK-norm + NeoX RoPE (native BF16 cos_sin_cache)
// + optional BF16 paged KV cache insert into BLNHC layout.
template <bool HAS_ROPE, bool WRITE_KV_CACHE>
__global__ void __launch_bounds__(128, 4)
muse_qknorm_rope_kv_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int num_tokens,
    int num_slots,
    int qkvg_stride,
    int num_q_heads,
    int num_kv_heads,
    int64_t cache_block_stride,
    int64_t cache_head_stride,
    int64_t cache_token_stride,
    int page_size,
    float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head_global = blockIdx.y * 4 + warp_in_block;
    const int total_heads = num_q_heads + (WRITE_KV_CACHE ? 2 * num_kv_heads : num_kv_heads);
    if (head_global >= total_heads) return;

    const int64_t row_base = static_cast<int64_t>(tok) * qkvg_stride;

    if constexpr (WRITE_KV_CACHE) {
        if (head_global >= num_q_heads + num_kv_heads) {
            if (tok >= num_slots) return;
            const int64_t slot = slot_mapping[tok];
            if (slot < 0) return;
            const int vh = head_global - (num_q_heads + num_kv_heads);
            const int64_t v_off = row_base + (num_q_heads + num_kv_heads + vh) * 128;
            const int64_t blk = slot / page_size;
            const int64_t off_in_blk = slot % page_size;
            __nv_bfloat16* dst = kv_cache + blk * cache_block_stride + vh * cache_head_stride +
                                 off_in_blk * cache_token_stride + 128;
            reinterpret_cast<uint2*>(dst)[lane] = reinterpret_cast<const uint2*>(qkvg + v_off)[lane];
            return;
        }
    }

    const bool is_q = head_global < num_q_heads;
    const int h_idx = is_q ? head_global : (head_global - num_q_heads);
    const __nv_bfloat16* src = qkvg + row_base + head_global * 128;

    Bf16x2 lo, hi;
    lo.raw = reinterpret_cast<const uint32_t*>(src)[lane];
    hi.raw = reinterpret_cast<const uint32_t*>(src + 64)[lane];

    float x0 = __bfloat162float(lo.v[0]);
    float x1 = __bfloat162float(lo.v[1]);
    float y0 = __bfloat162float(hi.v[0]);
    float y1 = __bfloat162float(hi.v[1]);

    float sq = x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1;
    sq = warp_reduce_sum(sq);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    lo.v[0] = __float2bfloat16(x0 * inv_rms);
    lo.v[1] = __float2bfloat16(x1 * inv_rms);
    hi.v[0] = __float2bfloat16(y0 * inv_rms);
    hi.v[1] = __float2bfloat16(y1 * inv_rms);

    if constexpr (HAS_ROPE) {
        const int64_t pos = positions[tok];
        const __nv_bfloat16* cs = cos_sin_cache + pos * 128;
        Bf16x2 cv, sv;
        cv.raw = reinterpret_cast<const uint32_t*>(cs)[lane];
        sv.raw = reinterpret_cast<const uint32_t*>(cs + 64)[lane];
        float cx = __bfloat162float(cv.v[0]);
        float cy = __bfloat162float(cv.v[1]);
        float sx = __bfloat162float(sv.v[0]);
        float sy = __bfloat162float(sv.v[1]);
        float fx0 = __bfloat162float(lo.v[0]);
        float fx1 = __bfloat162float(lo.v[1]);
        float fy0 = __bfloat162float(hi.v[0]);
        float fy1 = __bfloat162float(hi.v[1]);
        lo.v[0] = __float2bfloat16(fx0 * cx - fy0 * sx);
        lo.v[1] = __float2bfloat16(fx1 * cy - fy1 * sy);
        hi.v[0] = __float2bfloat16(fy0 * cx + fx0 * sx);
        hi.v[1] = __float2bfloat16(fy1 * cy + fx1 * sy);
    }

    if (is_q) {
        __nv_bfloat16* dst = q_out + static_cast<int64_t>(tok) * (num_q_heads * 128) + h_idx * 128;
        reinterpret_cast<uint32_t*>(dst)[lane] = lo.raw;
        reinterpret_cast<uint32_t*>(dst + 64)[lane] = hi.raw;
    } else if constexpr (WRITE_KV_CACHE) {
        if (tok >= num_slots) return;
        const int64_t slot = slot_mapping[tok];
        if (slot < 0) return;
        const int64_t blk = slot / page_size;
        const int64_t off_in_blk = slot % page_size;
        __nv_bfloat16* dst = kv_cache + blk * cache_block_stride + h_idx * cache_head_stride +
                             off_in_blk * cache_token_stride;
        reinterpret_cast<uint32_t*>(dst)[lane] = lo.raw;
        reinterpret_cast<uint32_t*>(dst + 64)[lane] = hi.raw;
    } else {
        __nv_bfloat16* dst = k_out + static_cast<int64_t>(tok) * (num_kv_heads * 128) + h_idx * 128;
        reinterpret_cast<uint32_t*>(dst)[lane] = lo.raw;
        reinterpret_cast<uint32_t*>(dst + 64)[lane] = hi.raw;
    }
}

// 416-thread (13-warp, 3 CTAs/SM) coalesced rank-1 update:
//   out_res[t, j] = bf16(fp32(out_in[t, j]) + (token_scale[t] * dot(x[t], a)) * b[j])
// Supports strided out_in rows (out_row_stride must be a multiple of 8 BF16 elements,
// matching packed QKVG gate slices) and emits contiguous BF16 out_res.
// When token_scale[t] == 0, copies out_in[t] bit-identically with no FP32 roundtrip.
template <int K, int N>
__global__ void __launch_bounds__(416, 3)
muse_rank1_add_kernel(
    const __nv_bfloat16* __restrict__ out_in,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ a_vec,
    const float* __restrict__ b_vec,
    const float* __restrict__ token_scale,
    __nv_bfloat16* __restrict__ out_res,
    int num_tokens,
    int64_t out_row_stride) {
    static_assert(K % 512 == 0 && N % 512 == 0, "K and N must be multiples of 512");
    constexpr int K_WARPS = K / 512;
    constexpr int N_WARPS = N / 512;
    static_assert(K_WARPS <= 13 && N_WARPS <= 13, "At most 13 warps");

    const int row = blockIdx.x;
    if (row >= num_tokens) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col0 = warp_id * 512 + lane_id * 8;
    const int col1 = col0 + 256;
    const int64_t out_in_base = static_cast<int64_t>(row) * out_row_stride;
    const int64_t out_res_base = static_cast<int64_t>(row) * N;

    const float scale = token_scale[row];
    if (scale == 0.0f) {
        if (warp_id < N_WARPS) {
            *reinterpret_cast<uint4*>(out_res + out_res_base + col0) =
                *reinterpret_cast<const uint4*>(out_in + out_in_base + col0);
            *reinterpret_cast<uint4*>(out_res + out_res_base + col1) =
                *reinterpret_cast<const uint4*>(out_in + out_in_base + col1);
        }
        return;
    }

    __shared__ float smem_warp[K_WARPS];
    __shared__ float smem_coeff;

    if (warp_id < K_WARPS) {
        const int64_t x_base = static_cast<int64_t>(row) * K;
        Bf16x8 x0, x1;
        x0.raw = *reinterpret_cast<const uint4*>(x_in + x_base + col0);
        x1.raw = *reinterpret_cast<const uint4*>(x_in + x_base + col1);
        float4 a0_lo = *reinterpret_cast<const float4*>(a_vec + col0);
        float4 a0_hi = *reinterpret_cast<const float4*>(a_vec + col0 + 4);
        float4 a1_lo = *reinterpret_cast<const float4*>(a_vec + col1);
        float4 a1_hi = *reinterpret_cast<const float4*>(a_vec + col1 + 4);

        float dot = 0.0f;
        dot = fmaf(__bfloat162float(x0.v[0]), a0_lo.x, dot);
        dot = fmaf(__bfloat162float(x0.v[1]), a0_lo.y, dot);
        dot = fmaf(__bfloat162float(x0.v[2]), a0_lo.z, dot);
        dot = fmaf(__bfloat162float(x0.v[3]), a0_lo.w, dot);
        dot = fmaf(__bfloat162float(x0.v[4]), a0_hi.x, dot);
        dot = fmaf(__bfloat162float(x0.v[5]), a0_hi.y, dot);
        dot = fmaf(__bfloat162float(x0.v[6]), a0_hi.z, dot);
        dot = fmaf(__bfloat162float(x0.v[7]), a0_hi.w, dot);
        dot = fmaf(__bfloat162float(x1.v[0]), a1_lo.x, dot);
        dot = fmaf(__bfloat162float(x1.v[1]), a1_lo.y, dot);
        dot = fmaf(__bfloat162float(x1.v[2]), a1_lo.z, dot);
        dot = fmaf(__bfloat162float(x1.v[3]), a1_lo.w, dot);
        dot = fmaf(__bfloat162float(x1.v[4]), a1_hi.x, dot);
        dot = fmaf(__bfloat162float(x1.v[5]), a1_hi.y, dot);
        dot = fmaf(__bfloat162float(x1.v[6]), a1_hi.z, dot);
        dot = fmaf(__bfloat162float(x1.v[7]), a1_hi.w, dot);

        dot = warp_reduce_sum(dot);
        if (lane_id == 0) smem_warp[warp_id] = dot;
    }
    __syncthreads();

    if (warp_id == 0) {
        float partial = (lane_id < K_WARPS) ? smem_warp[lane_id] : 0.0f;
        float total = warp_reduce_sum(partial);
        if (lane_id == 0) smem_coeff = total * scale;
    }
    __syncthreads();

    if (warp_id < N_WARPS) {
        const float coeff = smem_coeff;
        Bf16x8 o0, o1;
        o0.raw = *reinterpret_cast<const uint4*>(out_in + out_in_base + col0);
        o1.raw = *reinterpret_cast<const uint4*>(out_in + out_in_base + col1);
        float4 b0_lo = *reinterpret_cast<const float4*>(b_vec + col0);
        float4 b0_hi = *reinterpret_cast<const float4*>(b_vec + col0 + 4);
        float4 b1_lo = *reinterpret_cast<const float4*>(b_vec + col1);
        float4 b1_hi = *reinterpret_cast<const float4*>(b_vec + col1 + 4);

        o0.v[0] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[0]), __fmul_rn(coeff, b0_lo.x)));
        o0.v[1] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[1]), __fmul_rn(coeff, b0_lo.y)));
        o0.v[2] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[2]), __fmul_rn(coeff, b0_lo.z)));
        o0.v[3] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[3]), __fmul_rn(coeff, b0_lo.w)));
        o0.v[4] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[4]), __fmul_rn(coeff, b0_hi.x)));
        o0.v[5] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[5]), __fmul_rn(coeff, b0_hi.y)));
        o0.v[6] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[6]), __fmul_rn(coeff, b0_hi.z)));
        o0.v[7] = __float2bfloat16(__fadd_rn(__bfloat162float(o0.v[7]), __fmul_rn(coeff, b0_hi.w)));
        o1.v[0] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[0]), __fmul_rn(coeff, b1_lo.x)));
        o1.v[1] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[1]), __fmul_rn(coeff, b1_lo.y)));
        o1.v[2] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[2]), __fmul_rn(coeff, b1_lo.z)));
        o1.v[3] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[3]), __fmul_rn(coeff, b1_lo.w)));
        o1.v[4] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[4]), __fmul_rn(coeff, b1_hi.x)));
        o1.v[5] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[5]), __fmul_rn(coeff, b1_hi.y)));
        o1.v[6] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[6]), __fmul_rn(coeff, b1_hi.z)));
        o1.v[7] = __float2bfloat16(__fadd_rn(__bfloat162float(o1.v[7]), __fmul_rn(coeff, b1_hi.w)));

        *reinterpret_cast<uint4*>(out_res + out_res_base + col0) = o0.raw;
        *reinterpret_cast<uint4*>(out_res + out_res_base + col1) = o1.raw;
    }
}

}  // namespace muse_fusions

extern "C" {

void muse_sandwich_gemma_rmsnorm_6656(
    const void* x_in,
    const void* res_in,
    const void* w1,
    const void* w2,
    void* res_out,
    void* bf16_out,
    int num_tokens,
    float eps1,
    float eps2,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    muse_fusions::muse_sandwich_gemma_rmsnorm_6656_kernel<false><<<num_tokens, 416, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_in),
        static_cast<const __nv_bfloat16*>(res_in),
        static_cast<const __nv_bfloat16*>(w1),
        static_cast<const __nv_bfloat16*>(w2),
        static_cast<__nv_bfloat16*>(res_out),
        static_cast<__nv_bfloat16*>(bf16_out),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        num_tokens,
        eps1,
        eps2);
}

void muse_sandwich_gemma_rmsnorm_glp_6656(
    const void* direction,
    const void* dir_scale,
    const void* token_alpha,
    const void* x_in,
    const void* res_in,
    const void* w1,
    const void* w2,
    void* res_out,
    void* bf16_out,
    int num_tokens,
    float eps1,
    float eps2,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    muse_fusions::muse_sandwich_gemma_rmsnorm_6656_kernel<false, true><<<num_tokens, 416, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_in),
        static_cast<const __nv_bfloat16*>(res_in),
        static_cast<const __nv_bfloat16*>(w1),
        static_cast<const __nv_bfloat16*>(w2),
        static_cast<__nv_bfloat16*>(res_out),
        static_cast<__nv_bfloat16*>(bf16_out),
        nullptr,
        nullptr,
        nullptr,
        static_cast<const float*>(direction),
        static_cast<const float*>(dir_scale),
        static_cast<const float*>(token_alpha),
        num_tokens,
        eps1,
        eps2);
}

void muse_sandwich_gemma_rmsnorm_fp4_6656(
    const void* x_in,
    const void* res_in,
    const void* w1,
    const void* w2,
    void* res_out,
    void* fp4_out,
    void* sf_out,
    const void* input_global_scale_inv,
    int num_tokens,
    float eps1,
    float eps2,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    const int num_rows_padded = ((num_tokens + 127) / 128) * 128;
    muse_fusions::muse_sandwich_gemma_rmsnorm_6656_kernel<true><<<num_rows_padded, 416, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_in),
        static_cast<const __nv_bfloat16*>(res_in),
        static_cast<const __nv_bfloat16*>(w1),
        static_cast<const __nv_bfloat16*>(w2),
        static_cast<__nv_bfloat16*>(res_out),
        nullptr,
        static_cast<uint8_t*>(fp4_out),
        static_cast<uint8_t*>(sf_out),
        static_cast<const float*>(input_global_scale_inv),
        nullptr,
        nullptr,
        nullptr,
        num_tokens,
        eps1,
        eps2);
}

void muse_qknorm_rope_kv_insert(
    const void* qkvg,
    const void* positions,
    const void* cos_sin_cache,
    const void* slot_mapping,
    void* q_out,
    void* kv_cache,
    int num_tokens,
    int num_slots,
    int qkvg_stride,
    int num_q_heads,
    int num_kv_heads,
    int64_t cache_block_stride,
    int64_t cache_head_stride,
    int64_t cache_token_stride,
    int page_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    int total_heads = num_q_heads + 2 * num_kv_heads;
    dim3 grid(num_tokens, (total_heads + 3) / 4);
    muse_fusions::muse_qknorm_rope_kv_kernel<true, true><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkvg),
        static_cast<const int64_t*>(positions),
        static_cast<const __nv_bfloat16*>(cos_sin_cache),
        static_cast<const int64_t*>(slot_mapping),
        static_cast<__nv_bfloat16*>(q_out),
        nullptr,
        static_cast<__nv_bfloat16*>(kv_cache),
        num_tokens,
        num_slots,
        qkvg_stride,
        num_q_heads,
        num_kv_heads,
        cache_block_stride,
        cache_head_stride,
        cache_token_stride,
        page_size,
        eps);
}

void muse_qknorm_nope(
    const void* qkvg,
    void* q_out,
    void* k_out,
    int num_tokens,
    int qkvg_stride,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    int total_heads = num_q_heads + num_kv_heads;
    dim3 grid(num_tokens, (total_heads + 3) / 4);
    muse_fusions::muse_qknorm_rope_kv_kernel<false, false><<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkvg),
        nullptr,
        nullptr,
        nullptr,
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(k_out),
        nullptr,
        num_tokens,
        0,
        qkvg_stride,
        num_q_heads,
        num_kv_heads,
        0,
        0,
        0,
        1,
        eps);
}

void muse_rank1_add_4096_6656(
    const void* out_in,
    const void* x_in,
    const void* a_vec,
    const void* b_vec,
    const void* token_scale,
    void* out_res,
    int num_tokens,
    int64_t out_row_stride,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    muse_fusions::muse_rank1_add_kernel<4096, 6656><<<num_tokens, 416, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out_in),
        static_cast<const __nv_bfloat16*>(x_in),
        static_cast<const float*>(a_vec),
        static_cast<const float*>(b_vec),
        static_cast<const float*>(token_scale),
        static_cast<__nv_bfloat16*>(out_res),
        num_tokens,
        out_row_stride);
}

void muse_rank1_add_6656_4096(
    const void* out_in,
    const void* x_in,
    const void* a_vec,
    const void* b_vec,
    const void* token_scale,
    void* out_res,
    int num_tokens,
    int64_t out_row_stride,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    muse_fusions::muse_rank1_add_kernel<6656, 4096><<<num_tokens, 416, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out_in),
        static_cast<const __nv_bfloat16*>(x_in),
        static_cast<const float*>(a_vec),
        static_cast<const float*>(b_vec),
        static_cast<const float*>(token_scale),
        static_cast<__nv_bfloat16*>(out_res),
        num_tokens,
        out_row_stride);
}

}  // extern "C"
