// SPDX-License-Identifier: Apache-2.0
// Two-stage drafter screening inspired by aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare.

#include <climits>

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

using BF = __nv_bfloat16;

constexpr int Tile = 64;
constexpr int Threads = 128;
constexpr int MaxTiles = 4096;
constexpr int RowPicks = 32;

// Humming 0.1.22 W4A16 stores K16 slabs, then N64 tiles, then
// [lane in the BF16 MMA fragment][N16 subgroup][8 FP4 nibbles].
// A word in native order holds the four K2 pairs (N0,K0), (N0,K8),
// (N8,K0), (N8,K8). The software dequantizer interleaves its two N rows.
__device__ __forceinline__ uint32_t native_order(uint32_t x) {
    return (x & 0xf000000fu)
        | ((x & 0x000000f0u) << 4) | ((x & 0x00000f00u) << 8)
        | ((x & 0x0000f000u) << 12) | ((x & 0x000f0000u) >> 12)
        | ((x & 0x00f00000u) >> 8) | ((x & 0x0f000000u) >> 4);
}

template<bool Native>
__device__ __forceinline__ uint32_t weight_word(uint32_t x) {
    if constexpr (Native) return x;
    return native_order(x);
}

template<bool Native>
__global__ void build_signs(const uint32_t* weight, const uint8_t* scale,
                             const float* global, uint16_t* signs,
                             int k32, int weight_stride, int scale_stride) {
    const int step = blockIdx.x;
    const int tile = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = lane / 4;
    const int quad = lane % 4;
    const int pair = row * 16 + (quad % 2) * 8 + warp;
    const int shift = (quad / 2) * 8;
    const bool global_sign = __float_as_uint(*global) >> 31;
    uint32_t packed = 0;
    #pragma unroll
    for (int slab = 0; slab < 2; ++slab) {
        const auto* w = weight + (step * 2 + slab) * weight_stride + tile * 128 + pair;
        const auto* s = scale + (step * 2 + slab) * scale_stride + tile * Tile;
        const uint32_t w0 = weight_word<Native>(w[0]) >> shift;
        const uint32_t w1 = weight_word<Native>(w[4]) >> shift;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t a = w0 >> (16 * half);
            const uint32_t b = w1 >> (16 * half);
            uint32_t bits = ((a >> 3) & 1) | ((a >> 6) & 2)
                          | ((b >> 1) & 4) | ((b >> 4) & 8);
            // Scale bytes are laid out [row % 8][row / 8] inside each N64.
            if (global_sign ^ bool(s[row * 8 + warp * 2 + half] & 128)) bits ^= 15;
            packed |= bits << (slab * 8 + half * 4);
        }
    }
    signs[(tile * k32 + step) * Threads + threadIdx.x] = packed;
}

__global__ void quantize_rows(const BF* x, int8_t* q, int k) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ Reduce::TempStorage reduce;
    __shared__ float inverse;
    x += blockIdx.x * k;
    q += blockIdx.x * k;
    float peak = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        peak = fmaxf(peak, fabsf(__bfloat162float(x[i])));
    peak = Reduce(reduce).Reduce(peak, cuda::maximum<>{});
    if (threadIdx.x == 0) inverse = peak > 0 ? 127.f / peak : 0.f;
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        // Put both K4 halves of each MMA B fragment in one aligned uint2.
        const int offset = (i & ~31) + ((i & 12) << 1) + ((i & 16) >> 2) + (i & 3);
        q[offset] = __float2int_rn(__bfloat162float(x[i]) * inverse);
    }
}

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid = true) {
    const uint32_t smem = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void commit_copies() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_copies() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

template<typename T, int Rows, int Chunk, int CopyThreads = Threads>
__device__ __forceinline__ void stage_x(T* dst, const T* x, int m, int k, int start) {
    constexpr int Vec = 16 / sizeof(T);
    constexpr int Vectors = Chunk / Vec;
    constexpr int Stride = Chunk + Vec;
    #pragma unroll
    for (int i = threadIdx.x; i < Rows * Vectors; i += CopyThreads) {
        const int row = i / Vectors;
        const int col = i % Vectors * Vec;
        copy16(dst + row * Stride + col,
               x + (row < m ? row * k + start + col : 0), row < m);
    }
}

__device__ __forceinline__ uint32_t sign_bytes(uint32_t bits) {
    // Spread four bits into the low bit of each byte, then map 0/1 to +1/-1.
    const uint32_t bytes = ((bits & 15) * 0x00204081u) & 0x01010101u;
    return (bytes * 254u) | 0x01010101u;
}

__device__ __forceinline__ void mma_sign(int* d, const uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A is 16 vocab rows and B is eight activations. Four warps cover each
// N64 tile. Large batches stage each activation slab for several tiles at once.
template<int Groups, int Tiles>
__global__ void screen(const int8_t* q, const uint16_t* signs, float* scores,
                       int m, int k, int vocab, int num_tiles) {
    constexpr int Chunk = 128;
    constexpr int Stride = Chunk + 16;
    constexpr int Block = Threads * Tiles;
    __shared__ __align__(16) int8_t xs[2][Groups * 8 * Stride];
    __shared__ int maxima[Tiles][4][Groups * 8];
    const int tile_in_block = threadIdx.x / Threads;
    const int tile = blockIdx.x * Tiles + tile_in_block;
    const int thread_in_tile = threadIdx.x % Threads;
    const int lane = thread_in_tile % 32;
    const int warp = thread_in_tile / 32;
    const auto* sign_tile = signs + min(tile, num_tiles - 1) * (k / 32) * Threads;
    int acc[Groups][4] = {};

    stage_x<int8_t, Groups * 8, Chunk, Block>(xs[0], q, m, k, 0);
    commit_copies();
    for (int start = 0, buf = 0; start < k; start += Chunk, buf ^= 1) {
        wait_copies();
        if (start + Chunk < k) {
            stage_x<int8_t, Groups * 8, Chunk, Block>(xs[buf ^ 1], q, m, k, start + Chunk);
            commit_copies();
        }
        #pragma unroll
        for (int j = 0; j < Chunk; j += 32) {
            const uint32_t s = tile < num_tiles
                ? sign_tile[((start + j) / 32) * Threads + thread_in_tile] : 0;
            const uint4 w = {sign_bytes(s), sign_bytes(s >> 4),
                             sign_bytes(s >> 8), sign_bytes(s >> 12)};
            #pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const auto* b = reinterpret_cast<const uint2*>(
                    xs[buf] + (g * 8 + lane / 4) * Stride + j + (lane % 4) * 8);
                const uint2 frag = *b;
                mma_sign(acc[g], w, frag.x, frag.y);
            }
        }
        __syncthreads();
    }

    const int n = tile * Tile + warp * 16 + lane / 4;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int best = max(n < vocab ? acc[g][p] : INT_MIN,
                           n + 8 < vocab ? acc[g][p + 2] : INT_MIN);
            #pragma unroll
            for (int d = 16; d >= 4; d /= 2)
                best = max(best, __shfl_xor_sync(0xffffffff, best, d));
            if (lane < 4) maxima[tile_in_block][warp][g * 8 + 2 * lane + p] = best;
        }
    }
    __syncthreads();
    if (tile < num_tiles && thread_in_tile < m) {
        const int row = thread_in_tile;
        const auto& mx = maxima[tile_in_block];
        const int best = max(max(mx[0][row], mx[1][row]), max(mx[2][row], mx[3][row]));
        scores[row * num_tiles + tile] = static_cast<float>(best);
    }
}

constexpr int SelectThreads = 256;
constexpr int SortItems = MaxTiles / SelectThreads;
using TileSort = cub::BlockRadixSort<uint32_t, SelectThreads, SortItems, int>;

__global__ void rank_tiles(const float* scores, int* picks, int tiles) {
    __shared__ TileSort::TempStorage sort;
    uint32_t key[SortItems];
    int id[SortItems];
    #pragma unroll
    for (int i = 0; i < SortItems; ++i) {
        const int tile = threadIdx.x * SortItems + i;
        id[i] = tile;
        // Exact integer screen scores fit in 21 bits for K <= 8192.
        key[i] = tile < tiles ? int(scores[blockIdx.x * tiles + tile]) + (1 << 20) : 0;
    }
    TileSort(sort).SortDescendingBlockedToStriped(key, id, 0, 21);
    // CUB's stable sort preserves ascending tile IDs on equal scores.
    if (threadIdx.x < min(RowPicks, tiles))
        picks[threadIdx.x * gridDim.x + blockIdx.x] = id[0];
}

__global__ void batch_union(const int* picks, int* selected, int m, int tiles, int count) {
    using OutputSort = cub::BlockRadixSort<int, SelectThreads, 1>;
    __shared__ union {
        TileSort::TempStorage priorities;
        OutputSort::TempStorage output;
    } sort;
    __shared__ int priority[MaxTiles];

    const int pick_count = min(RowPicks, tiles) * m;
    for (int i = threadIdx.x; i < MaxTiles; i += SelectThreads)
        priority[i] = pick_count + i;
    __syncthreads();
    // Rank-major order includes every row's rank r before any row's rank r+1.
    for (int i = threadIdx.x; i < pick_count; i += SelectThreads)
        atomicMin(priority + picks[i], i);
    __syncthreads();

    uint32_t key[SortItems];
    int id[SortItems];
    #pragma unroll
    for (int i = 0; i < SortItems; ++i) {
        const int tile = threadIdx.x * SortItems + i;
        id[i] = tile;
        key[i] = priority[tile];
    }
    TileSort(sort.priorities).SortBlockedToStriped(key, id, 0, 13);
    const int tile = threadIdx.x < count ? id[0] : MaxTiles;
    __syncthreads();
    // Vocabulary order makes local indices monotonic in vocabulary ID.
    int ascending[1] = {tile};
    OutputSort(sort.output).Sort(ascending, 0, 13);
    if (threadIdx.x < count) selected[threadIdx.x] = ascending[0];
}

__device__ __forceinline__ uint2 scale_pair(uint16_t s) {
    uint32_t v;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(v) : "h"(s));
    return {__byte_perm(v, v, 0x1010), __byte_perm(v, v, 0x3232)};
}

__device__ __forceinline__ uint4 dequantize(uint32_t packed, uint2 s) {
    uint4 b;
    asm("{ .reg .b8 a, b, c, d; mov.b32 {a,b,c,d}, %4; "
        "cvt.rn.bf16x2.e2m1x2 %0, a; cvt.rn.bf16x2.e2m1x2 %1, b; "
        "cvt.rn.bf16x2.e2m1x2 %2, c; cvt.rn.bf16x2.e2m1x2 %3, d; }"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(packed));
    asm("mul.rn.bf16x2 %0, %0, %4; mul.rn.bf16x2 %1, %1, %4; "
        "mul.rn.bf16x2 %2, %2, %5; mul.rn.bf16x2 %3, %3, %5;"
        : "+r"(b.x), "+r"(b.y), "+r"(b.z), "+r"(b.w) : "r"(s.x), "r"(s.y));
    return b;
}

__device__ __forceinline__ void mma_exact(float* d, uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int ExactChunk = 64;

template<int Rows>
struct alignas(16) ExactStage {
    static constexpr int Stride = ExactChunk + 8;
    BF x[Rows * Stride];
    uint32_t weight[ExactChunk / 16][Threads];
    uint8_t scale[ExactChunk / 16][Tile];
};

template<int Rows>
__device__ __forceinline__ void stage_exact(
    ExactStage<Rows>& dst, const BF* x, const uint32_t* weight, const uint8_t* scale,
    int m, int k, int start, int weight_stride, int scale_stride) {
    stage_x<BF, Rows, ExactChunk>(dst.x, x, m, k, start);
    const int slab = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    copy16(dst.weight[slab] + lane * 4,
           weight + (start / 16 + slab) * weight_stride + lane * 4);
    if (threadIdx.x < ExactChunk / 16 * Tile / 16) {
        const int s = threadIdx.x / 4;
        const int offset = threadIdx.x % 4 * 16;
        copy16(dst.scale[s] + offset, scale + (start / 16 + s) * scale_stride + offset);
    }
}

template<int Groups, bool Native>
__global__ void exact_tiles(
    const BF* x, const uint32_t* weight, const uint8_t* scale, const int* ids,
    float* partial, int m, int k, int weight_stride, int scale_stride) {
    using Stage = ExactStage<Groups * 16>;
    __shared__ Stage stages[2];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int tile_id = ids[blockIdx.x];
    weight += tile_id * Threads;
    scale += tile_id * Tile;
    const int chunks = k / ExactChunk;
    const int begin = chunks * blockIdx.y / gridDim.y * ExactChunk;
    const int end = chunks * (blockIdx.y + 1) / gridDim.y * ExactChunk;
    float acc[Groups][2][4] = {};

    stage_exact(stages[0], x, weight, scale, m, k, begin, weight_stride, scale_stride);
    commit_copies();
    for (int start = begin, buf = 0; start < end; start += ExactChunk, buf ^= 1) {
        wait_copies();
        if (start + ExactChunk < end) {
            stage_exact(stages[buf ^ 1], x, weight, scale, m, k, start + ExactChunk,
                        weight_stride, scale_stride);
            commit_copies();
        }
        const Stage& stage = stages[buf];
        #pragma unroll
        for (int s = 0; s < ExactChunk / 16; ++s) {
            const auto* scales = reinterpret_cast<const uint16_t*>(stage.scale[s]);
            const uint2 sf = scale_pair(scales[lane / 4 * 4 + warp]);
            const uint4 b = dequantize(weight_word<Native>(stage.weight[s][lane * 4 + warp]), sf);
            #pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const int offset = (g * 16 + lane / 4) * Stage::Stride + s * 16 + (lane % 4) * 2;
                const auto* a = reinterpret_cast<const uint32_t*>(stage.x + offset);
                constexpr int Bottom = 8 * Stage::Stride / 2;
                const uint4 frag = {a[0], a[Bottom], a[4], a[Bottom + 4]};
                mma_exact(acc[g][0], frag, b.x, b.y);
                mma_exact(acc[g][1], frag, b.z, b.w);
            }
        }
        __syncthreads();
    }

    const int width = gridDim.x * Tile;
    const int col = blockIdx.x * Tile + warp * 16 + (lane % 4) * 2;
    partial += blockIdx.y * m * width + col;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = g * 16 + lane / 4 + i * 8;
            if (row < m) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float2 a = {acc[g][j][2 * i], acc[g][j][2 * i + 1]};
                    *reinterpret_cast<float2*>(partial + row * width + j * 8) = a;
                }
            }
        }
    }
}

__global__ void reduce_exact(const float* partial, const int* ids, const float* global,
                             BF* logits, int elements, int width, int splits, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int col = i % width;
    const int token = ids[col / Tile] * Tile + col % Tile;
    float acc = partial[i];
    for (int s = 1; s < splits; ++s) acc += partial[i + s * elements];
    // Humming applies the FP32 tensor scale in its epilogue before the BF16 cast.
    logits[i] = __float2bfloat16(token < vocab ? acc * *global : -CUDART_INF_F);
}

template<typename Index>
__global__ void map_candidates(const Index* local, const BF* values, const int* tiles,
                               int64_t* ids, float* logits, int elements,
                               float multiplier, float soft_cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int col = local[i];
    ids[i] = tiles[col / Tile] * Tile + col % Tile;
    const float value = __bfloat162float(values[i]) * multiplier;
    logits[i] = soft_cap > 0 ? tanhf(value / soft_cap) * soft_cap : value;
}

}  // namespace

extern "C" int muse_head_build(const uint32_t* weight, const uint8_t* scale, const float* global,
                               uint16_t* signs, int k, int tiles, int weight_stride,
                               int scale_stride, int native, cudaStream_t stream) {
    const dim3 grid(k / 32, tiles);
    const auto launch = native ? build_signs<true> : build_signs<false>;
    launch<<<grid, Threads, 0, stream>>>(weight, scale, global, signs, k / 32,
                                       weight_stride, scale_stride);
    return cudaGetLastError();
}

extern "C" int muse_head_screen(const BF* x, const uint16_t* signs, int8_t* q, float* scores,
                                int m, int k, int vocab, cudaStream_t stream) {
    quantize_rows<<<m, 256, 0, stream>>>(x, q, k);
    const int tiles = (vocab + Tile - 1) / Tile;
    if (m <= 16) {
        const auto launch = m <= 8 ? screen<1, 1> : screen<2, 1>;
        launch<<<tiles, Threads, 0, stream>>>(q, signs, scores, m, k, vocab, tiles);
    } else if (m <= 32) {
        screen<4, 2><<<(tiles + 1) / 2, Threads * 2, 0, stream>>>(q, signs, scores, m, k, vocab, tiles);
    } else {
        screen<8, 4><<<(tiles + 3) / 4, Threads * 4, 0, stream>>>(q, signs, scores, m, k, vocab, tiles);
    }
    return cudaGetLastError();
}

extern "C" int muse_head_select(const float* scores, int* picks, int* ids, int m, int tiles,
                                int count, cudaStream_t stream) {
    rank_tiles<<<m, SelectThreads, 0, stream>>>(scores, picks, tiles);
    batch_union<<<1, SelectThreads, 0, stream>>>(picks, ids, m, tiles, count);
    return cudaGetLastError();
}

template<bool Native>
void launch_exact(const BF* x, const uint32_t* weight, const uint8_t* scale, const int* ids,
                  float* partial, int m, int k, int weight_stride, int scale_stride,
                  dim3 grid, cudaStream_t stream) {
    const auto launch = m <= 16 ? exact_tiles<1, Native>
                      : m <= 32 ? exact_tiles<2, Native> : exact_tiles<4, Native>;
    launch<<<grid, Threads, 0, stream>>>(x, weight, scale, ids, partial, m, k, weight_stride, scale_stride);
}

extern "C" int muse_head_exact(
    const BF* x, const uint32_t* weight, const uint8_t* scale, const float* global,
    const int* ids, float* partial, BF* logits, int m, int k, int vocab,
    int weight_stride, int scale_stride, int count, int splits, int native, cudaStream_t stream) {
    const dim3 grid(count, splits);
    if (native)
        launch_exact<true>(x, weight, scale, ids, partial, m, k, weight_stride, scale_stride, grid, stream);
    else
        launch_exact<false>(x, weight, scale, ids, partial, m, k, weight_stride, scale_stride, grid, stream);
    const int elements = m * count * Tile;
    reduce_exact<<<(elements + 255) / 256, 256, 0, stream>>>(
        partial, ids, global, logits, elements, count * Tile, splits, vocab);
    return cudaGetLastError();
}

extern "C" int muse_head_map(const void* local, const BF* values, const int* tiles,
                             int64_t* ids, float* logits, int elements, int int64_indices,
                             float multiplier, float soft_cap, cudaStream_t stream) {
    const int blocks = (elements + Threads - 1) / Threads;
    if (int64_indices)
        map_candidates<<<blocks, Threads, 0, stream>>>(
            static_cast<const int64_t*>(local), values, tiles, ids, logits, elements, multiplier, soft_cap);
    else
        map_candidates<<<blocks, Threads, 0, stream>>>(
            static_cast<const int*>(local), values, tiles, ids, logits, elements, multiplier, soft_cap);
    return cudaGetLastError();
}
