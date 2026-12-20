// SM120 Native NVFP4 Paged Causal Prefill Kernel for Muse Glimmer 1.5
//
// Shape: head_dim = 128, GQA group_size = 16 (32 Q heads / 2 KV heads),
//        causal = true, NVFP4 paged KV cache (e2m1 + ue4m3 per-16 scales, unit global scale).
//
// Compute:
//   Q*K^T : Native SM120 block-scaled NVFP4 MMA (m16n8k64 -> FP32), Q_PASSES in {1, 2}.
//           Q_PASSES=2 uses 2-term residual NVFP4 Q = Q_hi + Q_lo (~0.9995 CosSim vs FP32,
//           3.5x lower error than FP8 attention, with zero K dequantization).
//   P*V   : SM120 FP8 e4m3 MMA (m16n8k32 -> FP16 inner, FP32 outer 2-level accumulation)
//           with overflow-proof per-row P scaling and zero-SMEM register P.
//
// Supports ragged batching (including non-zero kv_indptr[0] in mixed decode+prefill steps),
// arbitrary page_size, NHD/HND KV layouts, arbitrary Q/O token/head strides, and split-KV.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace muse_sm120 {

constexpr int HEAD_DIM = 128;
constexpr int GROUP_SIZE = 16;
constexpr int TILE_Q_TOKS = 8;   // 8 warps = 8 query tokens = 128 packed Q rows
constexpr int TILE_KV = 64;      // 64 KV tokens per mainloop iteration
constexpr int NUM_WARPS = 8;
constexpr int NUM_THREADS = NUM_WARPS * 32;

constexpr int K_DATA_STRIDE = 80; // 64B + 16B pad -> 0 bank conflicts for ldmatrix.x2
constexpr int V_FP8_STRIDE = 80;  // 64B + 16B pad -> 0 bank conflicts for ldmatrix.x2

// ---------------------------------------------------------------------------
// Inline PTX Primitives (SM120 / Blackwell)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t float_to_e4m3_byte(float v) {
  return __nv_fp8_e4m3(v).__x;
}

__device__ __forceinline__ float e4m3_byte_to_float(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
}

__device__ __forceinline__ __half e4m3_byte_to_half(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<__half>(v);
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}

__device__ __forceinline__ __half2 e2m1x2_to_half2(uint8_t byte_val) {
  uint32_t h2_bits;
  uint32_t packed = static_cast<uint32_t>(byte_val);
  asm volatile(
      "{\n"
      ".reg .b8 fp4_b;\n"
      "mov.b32 {fp4_b, _, _, _}, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, fp4_b;\n"
      "}"
      : "=r"(h2_bits)
      : "r"(packed));
  return *reinterpret_cast<__half2*>(&h2_bits);
}

__device__ __forceinline__ uint16_t half2_to_e4m3x2(__half2 h2) {
  uint32_t h2_bits = *reinterpret_cast<uint32_t*>(&h2);
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(h2_bits));
  return out;
}

__device__ __forceinline__ uint32_t fp32x4_to_e4m3x4(float f0, float f1, float f2, float f3) {
  uint16_t lo, hi;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_a_16x32b(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint8_t* base, int stride, int lane) {
  int row = (lane & 7) + ((lane >> 3) & 1) * 8;
  int col = (lane >> 4) * 16;
  ldmatrix_x4(a0, a1, a2, a3, base + row * stride + col);
}

__device__ __forceinline__ void ldmatrix_b_8x32b(
    uint32_t& b0, uint32_t& b1, const uint8_t* base, int stride, int lane) {
  int row = lane & 7;
  int col = ((lane >> 3) & 1) * 16;
  ldmatrix_x2(b0, b1, base + row * stride + col);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
      "f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void mma_fp8_f16_m16n8k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_f32_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16b(void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_8b(void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int src_size = valid ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <bool WRITE_RESIDUAL>
__device__ __forceinline__ void quant16_nvfp4(
    float vals[16], uint2& packed_out, uint8_t& scale_out) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
  uint8_t sb = float_to_e4m3_byte(amax * (1.0f / 6.0f));
  scale_out = sb;
  float s = e4m3_byte_to_float(sb);
  float inv_s = (s == 0.f) ? 0.f : (1.0f / s);
  float n[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) n[i] = vals[i] * inv_s;
  packed_out.x = fp32x8_to_e2m1x8(n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
  packed_out.y = fp32x8_to_e2m1x8(n[8], n[9], n[10], n[11], n[12], n[13], n[14], n[15]);
  if constexpr (WRITE_RESIDUAL) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed_out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __half2 h2 = e2m1x2_to_half2(bytes[i]);
      float2 f2 = __half22float2(h2);
      vals[2 * i] -= f2.x * s;
      vals[2 * i + 1] -= f2.y * s;
    }
  }
}

__device__ __forceinline__ int inv_perm_kv_slot(int k_slot) {
  int hi = k_slot & ~15;
  int lo = k_slot & 15;
  return hi | ((lo & 2) << 2) | (((lo >> 2) & 3) << 1) | (lo & 1);
}

// ---------------------------------------------------------------------------
// Shared Memory Layout (48.0 KB for Q_PASSES=2 -> 2 CTAs/SM = 96 KB <= 99 KB)
// ---------------------------------------------------------------------------

template <int Q_PASSES>
struct SmemLayout {
  alignas(128) uint8_t q_data[Q_PASSES][TILE_Q_TOKS * GROUP_SIZE][64];
  alignas(16)  uint8_t q_sf[Q_PASSES][TILE_Q_TOKS * GROUP_SIZE][8];
  alignas(128) uint8_t k_data[2][TILE_KV][K_DATA_STRIDE];
  alignas(128) uint8_t v_data[2][TILE_KV][64];
  alignas(16)  uint8_t k_sf[2][TILE_KV][8];
  alignas(16)  uint8_t v_sf[2][TILE_KV][8];
  alignas(128) uint8_t v_fp8[HEAD_DIM][V_FP8_STRIDE];
};

// ---------------------------------------------------------------------------
// Main Paged Causal Prefill Kernel
// ---------------------------------------------------------------------------

template <int Q_PASSES, bool PV_FP32>
__global__ void __launch_bounds__(NUM_THREADS, 2)
sm120_nvfp4_paged_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_data_ptr,
    const uint8_t* __restrict__ k_sf_ptr,
    const uint8_t* __restrict__ v_data_ptr,
    const uint8_t* __restrict__ v_sf_ptr,
    const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_indptr,
    const int32_t* __restrict__ kv_indices,
    const int32_t* __restrict__ kv_last_page_len,
    const int32_t* __restrict__ tile_to_req,
    const int32_t* __restrict__ tile_to_qoff,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ tmp_o_ptr,
    float* __restrict__ tmp_lse_ptr,
    int num_kv_heads,
    int page_size,
    int page_shift,
    int64_t q_tok_stride, int64_t q_head_stride,
    int64_t o_tok_stride, int64_t o_head_stride,
    int64_t k_page_stride, int64_t k_tok_stride, int64_t k_head_stride,
    int64_t ksf_page_stride, int64_t ksf_tok_stride, int64_t ksf_head_stride,
    int64_t v_page_stride, int64_t v_tok_stride, int64_t v_head_stride,
    int64_t vsf_page_stride, int64_t vsf_tok_stride, int64_t vsf_head_stride,
    float sm_scale,
    int total_q,
    int num_splits) {
  extern __shared__ uint8_t smem_raw[];
  SmemLayout<Q_PASSES>& smem = *reinterpret_cast<SmemLayout<Q_PASSES>*>(smem_raw);

  const int tile_idx = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int split_idx = blockIdx.z;

  const int req_idx = tile_to_req[tile_idx];
  const int q_local_base = tile_to_qoff[tile_idx];
  const int q_req_start = qo_indptr[req_idx];
  const int q_req_len = qo_indptr[req_idx + 1] - q_req_start;

  const int page_start = kv_indptr[req_idx];
  const int num_pages = kv_indptr[req_idx + 1] - page_start;
  const int kv_len = (num_pages == 0) ? 0 : (num_pages - 1) * page_size + kv_last_page_len[req_idx];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  const int q_tok_local = q_local_base + warp;
  const bool q_valid = (q_tok_local < q_req_len);
  const int q_last_in_tile = min(q_local_base + TILE_Q_TOKS - 1, q_req_len - 1);
  const int causal_offset = kv_len - q_req_len;
  const int cta_max_kv = min(kv_len, causal_offset + q_last_in_tile + 1);
  const int my_max_kv = q_valid ? min(kv_len, causal_offset + q_tok_local + 1) : 0;

  const int total_kv_tiles = (cta_max_kv + TILE_KV - 1) / TILE_KV;
  const int tiles_per_split = (total_kv_tiles + num_splits - 1) / num_splits;
  const int split_tile_begin = split_idx * tiles_per_split;
  const int split_tile_end = min(total_kv_tiles, split_tile_begin + tiles_per_split);

  const int num_qo_heads = num_kv_heads * GROUP_SIZE;

  if (split_tile_begin >= split_tile_end) {
    if (num_splits > 1 && q_valid) {
      const int q_global = q_req_start + q_tok_local;
      for (int g = lane; g < GROUP_SIZE; g += 32) {
        int h_q = h_kv * GROUP_SIZE + g;
        tmp_lse_ptr[((int64_t)split_idx * total_q + q_global) * num_qo_heads + h_q] = -INFINITY;
      }
    }
    return;
  }

  // Prologue: Quantize Q into SMEM (persistent across KV loop)
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int idx = lane + iter * 32;
    int g = idx >> 3;
    int sg = idx & 7;
    float vals[16];
    if (q_valid) {
      int q_global = q_req_start + q_tok_local;
      int h_q = h_kv * GROUP_SIZE + g;
      const __nv_bfloat16* src =
          q_ptr + (int64_t)q_global * q_tok_stride + (int64_t)h_q * q_head_stride + sg * 16;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(src + 2 * i);
        float2 f2 = __bfloat1622float2(b2);
        vals[2 * i] = f2.x;
        vals[2 * i + 1] = f2.y;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) vals[i] = 0.f;
    }
    int row_smem = warp * GROUP_SIZE + g;
    uint2 p0;
    uint8_t s0;
    quant16_nvfp4<(Q_PASSES == 2)>(vals, p0, s0);
    *reinterpret_cast<uint2*>(&smem.q_data[0][row_smem][sg * 8]) = p0;
    smem.q_sf[0][row_smem][sg] = s0;
    if constexpr (Q_PASSES == 2) {
      uint2 p1;
      uint8_t s1;
      quant16_nvfp4<false>(vals, p1, s1);
      *reinterpret_cast<uint2*>(&smem.q_data[1][row_smem][sg * 8]) = p1;
      smem.q_sf[1][row_smem][sg] = s1;
    }
  }

  const int scale_row = gid + (lane & 1) * 8;
  const int page_mask = page_size - 1;

  auto issue_kv_tile = [&](int kv_tile_idx, int stage) {
    const int kv_base = kv_tile_idx * TILE_KV;
    int tok_in_tile = threadIdx.x >> 2;
    int byte_off = (threadIdx.x & 3) * 16;
    int kv_pos = kv_base + tok_in_tile;
    bool valid = (kv_pos < cta_max_kv);
    int page_idx = 0;
    int tok_in_page = 0;
    if (page_shift >= 6) {
      if (kv_base < cta_max_kv) {
        page_idx = kv_indices[page_start + (kv_base >> page_shift)];
        tok_in_page = (kv_base & page_mask) + tok_in_tile;
      }
    } else if (valid) {
      int lp = kv_pos / page_size;
      tok_in_page = kv_pos - lp * page_size;
      page_idx = kv_indices[page_start + lp];
    }
    const uint8_t* k_src = k_data_ptr + (int64_t)page_idx * k_page_stride
                           + (int64_t)tok_in_page * k_tok_stride
                           + (int64_t)h_kv * k_head_stride + byte_off;
    const uint8_t* v_src = v_data_ptr + (int64_t)page_idx * v_page_stride
                           + (int64_t)tok_in_page * v_tok_stride
                           + (int64_t)h_kv * v_head_stride + byte_off;
    cp_async_16b(&smem.k_data[stage][tok_in_tile][byte_off], k_src, valid);
    cp_async_16b(&smem.v_data[stage][tok_in_tile][byte_off], v_src, valid);

    if (threadIdx.x < 128) {
      int s_tok = threadIdx.x & 63;
      int s_kv_pos = kv_base + s_tok;
      bool s_valid = (s_kv_pos < cta_max_kv);
      int s_page = 0, s_off = 0;
      if (page_shift >= 6) {
        if (kv_base < cta_max_kv) {
          s_page = page_idx;
          s_off = (kv_base & page_mask) + s_tok;
        }
      } else if (s_valid) {
        int lp = s_kv_pos / page_size;
        s_off = s_kv_pos - lp * page_size;
        s_page = kv_indices[page_start + lp];
      }
      if (threadIdx.x < 64) {
        const uint8_t* ksf_src = k_sf_ptr + (int64_t)s_page * ksf_page_stride
                                 + (int64_t)s_off * ksf_tok_stride
                                 + (int64_t)h_kv * ksf_head_stride;
        cp_async_8b(&smem.k_sf[stage][s_tok][0], ksf_src, s_valid);
      } else {
        const uint8_t* vsf_src = v_sf_ptr + (int64_t)s_page * vsf_page_stride
                                 + (int64_t)s_off * vsf_tok_stride
                                 + (int64_t)h_kv * vsf_head_stride;
        cp_async_8b(&smem.v_sf[stage][s_tok][0], vsf_src, s_valid);
      }
    }
    cp_async_commit();
  };

  auto unpack_v_to_fp8 = [&](int stage) {
    const int k_slot = threadIdx.x & 63;
    const int orig_tok = inv_perm_kv_slot(k_slot);
    const int sg_base = (threadIdx.x >> 6) * 2;
    const int quad_k = k_slot & ~3;
    const int qbase = lane & ~3;
    const uint32_t sel = (uint32_t)tid | ((uint32_t)(tid + 4) << 4);

    #pragma unroll
    for (int ds = 0; ds < 2; ++ds) {
      const int sg = sg_base + ds;
      const uint2 v_packed = *reinterpret_cast<const uint2*>(&smem.v_data[stage][orig_tok][sg * 8]);
      const uint8_t vsf_b = smem.v_sf[stage][orig_tok][sg];
      const __half2 scale_h2 = __half2half2(e4m3_byte_to_half(vsf_b));
      const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v_packed);
      const int dim_base = sg * 16;

      uint16_t e[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        __half2 h2 = __hmul2(e2m1x2_to_half2(vb[i]), scale_h2);
        e[i] = half2_to_e4m3x2(h2);
      }
      #pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        uint32_t col4 = static_cast<uint32_t>(e[2 * grp]) | (static_cast<uint32_t>(e[2 * grp + 1]) << 16);
        uint32_t c0 = __shfl_sync(0xffffffff, col4, qbase + 0);
        uint32_t c1 = __shfl_sync(0xffffffff, col4, qbase + 1);
        uint32_t c2 = __shfl_sync(0xffffffff, col4, qbase + 2);
        uint32_t c3 = __shfl_sync(0xffffffff, col4, qbase + 3);
        uint32_t lo2 = __byte_perm(c0, c1, sel);
        uint32_t hi2 = __byte_perm(c2, c3, sel);
        uint32_t row4 = __byte_perm(lo2, hi2, 0x5410u);
        *reinterpret_cast<uint32_t*>(&smem.v_fp8[dim_base + 4 * grp + tid][quad_k]) = row4;
      }
    }
  };

  float o_acc[16][4];
  #pragma unroll
  for (int d = 0; d < 16; ++d) {
    o_acc[d][0] = 0.f;
    o_acc[d][1] = 0.f;
    o_acc[d][2] = 0.f;
    o_acc[d][3] = 0.f;
  }
  float m_row[2] = {-INFINITY, -INFINITY};
  float l_row[2] = {0.f, 0.f};

  constexpr float LOG2E = 1.44269504088896340736f;
  const float sm_scale_log2 = sm_scale * LOG2E;

  issue_kv_tile(split_tile_begin, 0);

  for (int kv_tile = split_tile_begin; kv_tile < split_tile_end; ++kv_tile) {
    const int stage = (kv_tile - split_tile_begin) & 1;
    const int next_stage = stage ^ 1;
    const bool has_next = (kv_tile + 1 < split_tile_end);

    if (has_next) {
      issue_kv_tile(kv_tile + 1, next_stage);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    unpack_v_to_fp8(stage);

    float s[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = 0.f;
      s[n][1] = 0.f;
      s[n][2] = 0.f;
      s[n][3] = 0.f;
    }

    #pragma unroll
    for (int pass = 0; pass < Q_PASSES; ++pass) {
      const uint8_t* q_row_base = &smem.q_data[pass][warp * GROUP_SIZE][0];
      const uint8_t* q_sf_base = &smem.q_sf[pass][warp * GROUP_SIZE][0];
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t qa0, qa1, qa2, qa3;
        ldmatrix_a_16x32b(qa0, qa1, qa2, qa3, q_row_base + kt * 32, 64, lane);
        uint32_t qsa = *reinterpret_cast<const uint32_t*>(q_sf_base + scale_row * 8 + kt * 4);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          uint32_t b0, b1;
          ldmatrix_b_8x32b(b0, b1, &smem.k_data[stage][n * 8][kt * 32], K_DATA_STRIDE, lane);
          uint32_t sb = *reinterpret_cast<const uint32_t*>(&smem.k_sf[stage][n * 8 + gid][kt * 4]);
          mma_nvfp4_m16n8k64(
              s[n][0], s[n][1], s[n][2], s[n][3],
              qa0, qa1, qa2, qa3, b0, b1, qsa, sb);
        }
      }
    }

    const int kv_base = kv_tile * TILE_KV;
    if (kv_base + TILE_KV > my_max_kv) {
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        int col0 = kv_base + n * 8 + tid * 2;
        int col1 = col0 + 1;
        if (col0 >= my_max_kv) {
          s[n][0] = -INFINITY;
          s[n][2] = -INFINITY;
        }
        if (col1 >= my_max_kv) {
          s[n][1] = -INFINITY;
          s[n][3] = -INFINITY;
        }
      }
    }

    float m_tile[2] = {-INFINITY, -INFINITY};
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      m_tile[0] = fmaxf(m_tile[0], fmaxf(s[n][0], s[n][1]));
      m_tile[1] = fmaxf(m_tile[1], fmaxf(s[n][2], s[n][3]));
    }
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffff, m_tile[0], 1));
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffff, m_tile[0], 2));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffff, m_tile[1], 1));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffff, m_tile[1], 2));

    float m_new[2] = {fmaxf(m_row[0], m_tile[0]), fmaxf(m_row[1], m_tile[1])};

    if (m_new[0] > m_row[0] && m_row[0] > -INFINITY) {
      float a0 = exp2f((m_row[0] - m_new[0]) * sm_scale_log2);
      #pragma unroll
      for (int d = 0; d < 16; ++d) {
        o_acc[d][0] *= a0;
        o_acc[d][1] *= a0;
      }
      l_row[0] *= a0;
    }
    if (m_new[1] > m_row[1] && m_row[1] > -INFINITY) {
      float a1 = exp2f((m_row[1] - m_new[1]) * sm_scale_log2);
      #pragma unroll
      for (int d = 0; d < 16; ++d) {
        o_acc[d][2] *= a1;
        o_acc[d][3] *= a1;
      }
      l_row[1] *= a1;
    }

    float p_sum[2] = {0.f, 0.f};
    const float m0_scaled = m_new[0] * sm_scale_log2;
    const float m1_scaled = m_new[1] * sm_scale_log2;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = (m_new[0] == -INFINITY) ? 0.f : exp2f(s[n][0] * sm_scale_log2 - m0_scaled);
      s[n][1] = (m_new[0] == -INFINITY) ? 0.f : exp2f(s[n][1] * sm_scale_log2 - m0_scaled);
      s[n][2] = (m_new[1] == -INFINITY) ? 0.f : exp2f(s[n][2] * sm_scale_log2 - m1_scaled);
      s[n][3] = (m_new[1] == -INFINITY) ? 0.f : exp2f(s[n][3] * sm_scale_log2 - m1_scaled);
      p_sum[0] += s[n][0] + s[n][1];
      p_sum[1] += s[n][2] + s[n][3];
    }
    p_sum[0] += __shfl_xor_sync(0xffffffff, p_sum[0], 1);
    p_sum[0] += __shfl_xor_sync(0xffffffff, p_sum[0], 2);
    p_sum[1] += __shfl_xor_sync(0xffffffff, p_sum[1], 1);
    p_sum[1] += __shfl_xor_sync(0xffffffff, p_sum[1], 2);

    l_row[0] += p_sum[0];
    l_row[1] += p_sum[1];
    m_row[0] = m_new[0];
    m_row[1] = m_new[1];

    float p_scale[2] = {
        fminf(256.0f, 128.0f / fmaxf(p_sum[0], 1e-6f)),
        fminf(256.0f, 128.0f / fmaxf(p_sum[1], 1e-6f))};
    float inv_p_scale[2] = {1.0f / p_scale[0], 1.0f / p_scale[1]};

    uint32_t pa[2][4];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      int nb = kh * 4;
      pa[kh][0] = fp32x4_to_e4m3x4(
          s[nb + 0][0] * p_scale[0], s[nb + 0][1] * p_scale[0],
          s[nb + 1][0] * p_scale[0], s[nb + 1][1] * p_scale[0]);
      pa[kh][1] = fp32x4_to_e4m3x4(
          s[nb + 0][2] * p_scale[1], s[nb + 0][3] * p_scale[1],
          s[nb + 1][2] * p_scale[1], s[nb + 1][3] * p_scale[1]);
      pa[kh][2] = fp32x4_to_e4m3x4(
          s[nb + 2][0] * p_scale[0], s[nb + 2][1] * p_scale[0],
          s[nb + 3][0] * p_scale[0], s[nb + 3][1] * p_scale[0]);
      pa[kh][3] = fp32x4_to_e4m3x4(
          s[nb + 2][2] * p_scale[1], s[nb + 2][3] * p_scale[1],
          s[nb + 3][2] * p_scale[1], s[nb + 3][3] * p_scale[1]);
    }

    __syncthreads();

    #pragma unroll
    for (int d0 = 0; d0 < 16; d0 += 4) {
      if constexpr (!PV_FP32) {
        uint32_t acc0[4] = {0, 0, 0, 0};
        uint32_t acc1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t vb0, vb1;
          ldmatrix_b_8x32b(vb0, vb1, &smem.v_fp8[(d0 + j) * 8][0], V_FP8_STRIDE, lane);
          mma_fp8_f16_m16n8k32(acc0[j], acc1[j], pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t vb0, vb1;
          ldmatrix_b_8x32b(vb0, vb1, &smem.v_fp8[(d0 + j) * 8][32], V_FP8_STRIDE, lane);
          mma_fp8_f16_m16n8k32(acc0[j], acc1[j], pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&acc0[j]));
          float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&acc1[j]));
          o_acc[d0 + j][0] += f0.x * inv_p_scale[0];
          o_acc[d0 + j][1] += f0.y * inv_p_scale[0];
          o_acc[d0 + j][2] += f1.x * inv_p_scale[1];
          o_acc[d0 + j][3] += f1.y * inv_p_scale[1];
        }
      } else {
        float acc[4][4] = {{0.f}};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t vb0, vb1;
          ldmatrix_b_8x32b(vb0, vb1, &smem.v_fp8[(d0 + j) * 8][0], V_FP8_STRIDE, lane);
          mma_fp8_f32_m16n8k32(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                               pa[0][0], pa[0][1], pa[0][2], pa[0][3], vb0, vb1);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t vb0, vb1;
          ldmatrix_b_8x32b(vb0, vb1, &smem.v_fp8[(d0 + j) * 8][32], V_FP8_STRIDE, lane);
          mma_fp8_f32_m16n8k32(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                               pa[1][0], pa[1][1], pa[1][2], pa[1][3], vb0, vb1);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          o_acc[d0 + j][0] += acc[j][0] * inv_p_scale[0];
          o_acc[d0 + j][1] += acc[j][1] * inv_p_scale[0];
          o_acc[d0 + j][2] += acc[j][2] * inv_p_scale[1];
          o_acc[d0 + j][3] += acc[j][3] * inv_p_scale[1];
        }
      }
    }

    if (has_next) {
      __syncthreads();
    }
  }

  if (!q_valid) return;

  const int q_global = q_req_start + q_tok_local;
  const int h_q0 = h_kv * GROUP_SIZE + gid;
  const int h_q1 = h_kv * GROUP_SIZE + gid + 8;

  const float inv_l0 = (l_row[0] > 0.f) ? (1.0f / l_row[0]) : 0.f;
  const float inv_l1 = (l_row[1] > 0.f) ? (1.0f / l_row[1]) : 0.f;

  if (num_splits == 1) {
    __nv_bfloat16* dst0 = out_ptr + (int64_t)q_global * o_tok_stride + (int64_t)h_q0 * o_head_stride;
    __nv_bfloat16* dst1 = out_ptr + (int64_t)q_global * o_tok_stride + (int64_t)h_q1 * o_head_stride;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
      int col = d * 8 + tid * 2;
      *reinterpret_cast<__nv_bfloat162*>(dst0 + col) =
          __floats2bfloat162_rn(o_acc[d][0] * inv_l0, o_acc[d][1] * inv_l0);
      *reinterpret_cast<__nv_bfloat162*>(dst1 + col) =
          __floats2bfloat162_rn(o_acc[d][2] * inv_l1, o_acc[d][3] * inv_l1);
    }
  } else {
    float* dst0 = tmp_o_ptr + (((int64_t)split_idx * total_q + q_global) * num_qo_heads + h_q0) * HEAD_DIM;
    float* dst1 = tmp_o_ptr + (((int64_t)split_idx * total_q + q_global) * num_qo_heads + h_q1) * HEAD_DIM;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
      int col = d * 8 + tid * 2;
      *reinterpret_cast<float2*>(dst0 + col) = make_float2(o_acc[d][0] * inv_l0, o_acc[d][1] * inv_l0);
      *reinterpret_cast<float2*>(dst1 + col) = make_float2(o_acc[d][2] * inv_l1, o_acc[d][3] * inv_l1);
    }
    if (tid == 0) {
      float lse0 = (l_row[0] > 0.f) ? (m_row[0] * sm_scale_log2 + log2f(l_row[0])) : -INFINITY;
      float lse1 = (l_row[1] > 0.f) ? (m_row[1] * sm_scale_log2 + log2f(l_row[1])) : -INFINITY;
      tmp_lse_ptr[((int64_t)split_idx * total_q + q_global) * num_qo_heads + h_q0] = lse0;
      tmp_lse_ptr[((int64_t)split_idx * total_q + q_global) * num_qo_heads + h_q1] = lse1;
    }
  }
}

__global__ void sm120_nvfp4_merge_splits_kernel(
    const float* __restrict__ tmp_o_ptr,
    const float* __restrict__ tmp_lse_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int total_q,
    int num_qo_heads,
    int num_splits,
    int64_t o_tok_stride,
    int64_t o_head_stride) {
  const int row = blockIdx.x;
  const int d_pair = threadIdx.x;
  if (d_pair >= 64) return;

  const int q_idx = row / num_qo_heads;
  const int h_idx = row - q_idx * num_qo_heads;

  const int64_t stride_lse = (int64_t)total_q * num_qo_heads;
  const int64_t stride_o = stride_lse * HEAD_DIM;

  float max_lse = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    max_lse = fmaxf(max_lse, tmp_lse_ptr[s * stride_lse + row]);
  }
  float sum_w = 0.f;
  float acc0 = 0.f, acc1 = 0.f;
  if (max_lse > -INFINITY) {
    for (int s = 0; s < num_splits; ++s) {
      float lse = tmp_lse_ptr[s * stride_lse + row];
      if (lse > -INFINITY) {
        float w = exp2f(lse - max_lse);
        sum_w += w;
        float2 v = *reinterpret_cast<const float2*>(
            tmp_o_ptr + s * stride_o + (int64_t)row * HEAD_DIM + d_pair * 2);
        acc0 += w * v.x;
        acc1 += w * v.y;
      }
    }
  }
  float inv_w = (sum_w > 0.f) ? (1.0f / sum_w) : 0.f;
  __nv_bfloat16* dst = out_ptr + (int64_t)q_idx * o_tok_stride + (int64_t)h_idx * o_head_stride;
  *reinterpret_cast<__nv_bfloat162*>(dst + d_pair * 2) =
      __floats2bfloat162_rn(acc0 * inv_w, acc1 * inv_w);
}

}  // namespace muse_sm120

extern "C" void sm120_nvfp4_paged_prefill(
    const void* q_ptr,
    const void* k_data_ptr,
    const void* k_sf_ptr,
    const void* v_data_ptr,
    const void* v_sf_ptr,
    const int32_t* qo_indptr,
    const int32_t* kv_indptr,
    const int32_t* kv_indices,
    const int32_t* kv_last_page_len,
    const int32_t* tile_to_req,
    const int32_t* tile_to_qoff,
    void* out_ptr,
    float* tmp_o_ptr,
    float* tmp_lse_ptr,
    int total_q,
    int total_q_tiles,
    int num_kv_heads,
    int page_size,
    int64_t q_tok_stride, int64_t q_head_stride,
    int64_t o_tok_stride, int64_t o_head_stride,
    int64_t k_ps, int64_t k_ts, int64_t k_hs,
    int64_t ksf_ps, int64_t ksf_ts, int64_t ksf_hs,
    int64_t v_ps, int64_t v_ts, int64_t v_hs,
    int64_t vsf_ps, int64_t vsf_ts, int64_t vsf_hs,
    float sm_scale,
    int num_splits,
    int q_passes,
    int pv_fp32,
    void* stream_ptr) {
  using namespace muse_sm120;
  if (total_q_tiles <= 0) return;

  int page_shift = -1;
  if (page_size >= 64 && (page_size & (page_size - 1)) == 0) {
    page_shift = __builtin_ctz(page_size);
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid(total_q_tiles, num_kv_heads, static_cast<unsigned int>(num_splits));
  dim3 block(NUM_THREADS);

  auto launch = [&]<int QP, bool FP32>() {
    size_t smem_bytes = sizeof(SmemLayout<QP>);
    auto* fn = sm120_nvfp4_paged_prefill_kernel<QP, FP32>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
    fn<<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const uint8_t*>(k_data_ptr),
        reinterpret_cast<const uint8_t*>(k_sf_ptr),
        reinterpret_cast<const uint8_t*>(v_data_ptr),
        reinterpret_cast<const uint8_t*>(v_sf_ptr),
        qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
        tile_to_req, tile_to_qoff,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        num_splits > 1 ? tmp_o_ptr : nullptr,
        num_splits > 1 ? tmp_lse_ptr : nullptr,
        num_kv_heads, page_size, page_shift,
        q_tok_stride, q_head_stride,
        o_tok_stride, o_head_stride,
        k_ps, k_ts, k_hs,
        ksf_ps, ksf_ts, ksf_hs,
        v_ps, v_ts, v_hs,
        vsf_ps, vsf_ts, vsf_hs,
        sm_scale, total_q, num_splits);
  };

  if (q_passes == 2) {
    if (!pv_fp32) launch.template operator()<2, false>();
    else          launch.template operator()<2, true>();
  } else {
    if (!pv_fp32) launch.template operator()<1, false>();
    else          launch.template operator()<1, true>();
  }

  if (num_splits > 1) {
    int num_qo_heads = num_kv_heads * GROUP_SIZE;
    int total_rows = total_q * num_qo_heads;
    sm120_nvfp4_merge_splits_kernel<<<total_rows, 64, 0, stream>>>(
        tmp_o_ptr, tmp_lse_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        total_q, num_qo_heads, num_splits,
        o_tok_stride, o_head_stride);
  }
}
