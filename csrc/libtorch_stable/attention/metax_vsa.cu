// SPDX-License-Identifier: Apache-2.0
// BF16 block-sparse attention for wave64. See docs/developing/vsa.md.
#include "../ops.h"
#include "../torch_utils.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mc_runtime.h>
#include <maca_bfloat16.h>
#include <cstdint>
#include <type_traits>

namespace {

using Vec4i = __NATIVE_VECTOR__(4, int);
using Vec2u = __NATIVE_VECTOR__(2, uint32_t);
using Vec4f = __NATIVE_VECTOR__(4, float);
using Vec2f = __NATIVE_VECTOR__(2, float);

constexpr int kWarpSize = 64;
constexpr int kNumWarps = 4;  // 256 threads (4 wave64s) per CTA
constexpr int kNumThreads = kNumWarps * kWarpSize;  // 256
constexpr int kCtaKv = 64;  // 64 KV rows per mainloop step
constexpr int kHeadDim = 128;
constexpr int kMmaD = 8;      // 8 * 16 = 128
constexpr int kMmaKv = 4;     // 4 * 16 = 64
constexpr int kNumCus = 104;  // MetaX C550 compute units
constexpr int kPersistentCtas =
    2 * kNumCus;  // 208 active CTAs (2 CTAs/CU = 8 waves/CU)
constexpr int kMaxPartialRows = 524288;  // 512K partial rows cap
constexpr float kLn2 = 0.693147180559945309417f;

// Exactly 32,768 bytes (32 KB) so 2 CTAs co-reside in each CU's 64 KB LDS.
struct __attribute__((aligned(16))) SharedStorage32K {
  uint64_t k_smem[64 * 32];         // 16 KB
  uint64_t v_smem[4 * 8 * 4 * 16];  // 16 KB
};
static_assert(sizeof(SharedStorage32K) == 32768,
              "SharedStorage32K must be 32 KB");

union __attribute__((aligned(16))) SharedStorage16K {
  uint64_t k_smem[64 * 32];
  uint64_t v_smem[4 * 8 * 4 * 16];
};
static_assert(sizeof(SharedStorage16K) == 16384,
              "SharedStorage16K must be 16 KB");

struct WorkItem {
  int32_t q_tile;
  int32_t head_idx;
  int32_t step_start;
  int32_t step_end;
  int32_t partial_row_base;  // -1: write OUT & LSE directly; >= 0: write FP32
                             // partial slot
};

struct SplitReduceItem {
  int32_t head_idx;
  int32_t q_row_start;
  int32_t part_base;
  int32_t split_stride;
  int32_t num_splits;
};

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __maca_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void pk_mul_f32x2(float* dst, float scale) {
  Vec2f a = {dst[0], dst[1]};
  Vec2f b = {scale, scale};
  Vec2f z = {0.0f, 0.0f};
  *reinterpret_cast<Vec2f*>(dst) = __builtin_mxc_pk_fma_f32(a, b, z);
}

__device__ __forceinline__ void pk_fma_f32x2(float* dst, const float* src,
                                             float scale, float bias) {
  Vec2f a = {src[0], src[1]};
  Vec2f b = {scale, scale};
  Vec2f c = {bias, bias};
  *reinterpret_cast<Vec2f*>(dst) = __builtin_mxc_pk_fma_f32(a, b, c);
}

__device__ __forceinline__ void ldg_b128_async(uint4& dst, const uint4* src) {
  auto* d = reinterpret_cast<Vec4i*>(&dst);
  auto* s = const_cast<Vec4i*>(reinterpret_cast<const Vec4i*>(src));
  *d = __builtin_mxc_ldg_b128_predicator(s, 0, true, true, false, false, true,
                                         1, MACA_ICMP_EQ);
}

__device__ __forceinline__ void permute_64bx4(const uint32_t src[4][2],
                                              uint32_t dst[4][2]) {
  dst[0][0] = __builtin_mxc_byte_perm(src[1][0], src[0][0], 0x05040100);
  dst[1][0] = __builtin_mxc_byte_perm(src[1][0], src[0][0], 0x07060302);
  dst[2][0] = __builtin_mxc_byte_perm(src[1][1], src[0][1], 0x05040100);
  dst[3][0] = __builtin_mxc_byte_perm(src[1][1], src[0][1], 0x07060302);
  dst[0][1] = __builtin_mxc_byte_perm(src[3][0], src[2][0], 0x05040100);
  dst[1][1] = __builtin_mxc_byte_perm(src[3][0], src[2][0], 0x07060302);
  dst[2][1] = __builtin_mxc_byte_perm(src[3][1], src[2][1], 0x05040100);
  dst[3][1] = __builtin_mxc_byte_perm(src[3][1], src[2][1], 0x07060302);
}

template <int BLOCK_SIZE, int CTA_Q>
__global__ __launch_bounds__(256) void build_schedule_kernel(
    const int32_t* __restrict__ COUNTS, WorkItem* __restrict__ worklist,
    SplitReduceItem* __restrict__ reduce_list,
    uint32_t* __restrict__ meta_counters, int total_heads, int q_tiles_per_head,
    int num_route_rows, int capacity, int max_work_items, int max_partial_rows,
    int max_reduce_items) {
  __shared__ int64_t s_q_step_pairs[256];
  __shared__ int s_b0[256];
  __shared__ int s_b1[256];
  __shared__ int s_b2[256];
  __shared__ int s_b3[256];
  __shared__ int s_offsets[4];
  __shared__ int s_partial_cursor;
  __shared__ int s_reduce_cursor;
  __shared__ int s_chunk_steps;
  __shared__ int s_can_split_all;

  const int tid = threadIdx.x;
  const int base_jobs = total_heads * q_tiles_per_head;
  constexpr int kTilesPerRoute = BLOCK_SIZE / CTA_Q;
  constexpr int kSubBlocks = BLOCK_SIZE / kCtaKv;
  constexpr int kReduceItemsPerTile = CTA_Q / 64;

  int64_t local_pairs = 0;
  for (int job = tid; job < base_jobs; job += 256) {
    const int head_idx = job / q_tiles_per_head;
    const int q_tile = job % q_tiles_per_head;
    const int c = COUNTS[head_idx * num_route_rows + (q_tile / kTilesPerRoute)];
    const int steps = (c > 0 && c <= capacity) ? (c * kSubBlocks) : 0;
    local_pairs += static_cast<int64_t>(steps) * CTA_Q;
  }
  s_q_step_pairs[tid] = local_pairs;
  if (tid == 0) {
    meta_counters[0] = 0u;
    s_partial_cursor = 0;
    s_reduce_cursor = 0;
  }
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_q_step_pairs[tid] += s_q_step_pairs[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    // Choose split boundaries in 64-token steps for both routing granularities.
    // Target ~1/4 of average CTA128 slot work (min 16 steps = 1024 KV tokens;
    // no artificial upper cap so large N >= 32768 with sufficient natural
    // parallelism does zero unnecessary split/reduce).
    const int64_t total_pairs = s_q_step_pairs[0];
    const int target =
        static_cast<int>(total_pairs / (128LL * kPersistentCtas * 4LL));
    int cs = 16;
    while (cs < target) {
      cs <<= 1;
    }
    s_chunk_steps = cs;
  }
  __syncthreads();

  const int chunk_steps = s_chunk_steps;

  int need_work = 0;
  int need_part_rows = 0;
  int need_red = 0;
  for (int job = tid; job < base_jobs; job += 256) {
    const int head_idx = job / q_tiles_per_head;
    const int q_tile = job % q_tiles_per_head;
    const int c = COUNTS[head_idx * num_route_rows + (q_tile / kTilesPerRoute)];
    const int steps = (c > 0 && c <= capacity) ? (c * kSubBlocks) : 0;
    if (steps > chunk_steps) {
      const int ns = (steps + chunk_steps - 1) / chunk_steps;
      need_work += ns;
      need_part_rows += ns * CTA_Q;
      need_red += kReduceItemsPerTile;
    } else {
      need_work += 1;
    }
  }
  s_b0[tid] = need_work;
  s_b1[tid] = need_part_rows;
  s_b2[tid] = need_red;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_b0[tid] += s_b0[tid + stride];
      s_b1[tid] += s_b1[tid + stride];
      s_b2[tid] += s_b2[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    s_can_split_all =
        (s_b2[0] > 0 && s_b0[0] <= max_work_items &&
         s_b1[0] <= max_partial_rows && s_b2[0] <= max_reduce_items)
            ? 1
            : 0;
  }
  __syncthreads();

  const bool do_split = (s_can_split_all != 0);
  const int eff_total_work = do_split ? s_b0[0] : base_jobs;
  const int avg_steps_x2 =
      static_cast<int>((2 * (s_q_step_pairs[0] / CTA_Q)) /
                       (eff_total_work > 0 ? eff_total_work : 1));
  const int t0 = (avg_steps_x2 > 2) ? avg_steps_x2 : 2;
  const int t1 = (avg_steps_x2 / 2 > 1) ? (avg_steps_x2 / 2) : 1;
  const int t2 = avg_steps_x2 / 4;

  int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int job = tid; job < base_jobs; job += 256) {
    const int head_idx = job / q_tiles_per_head;
    const int q_tile = job % q_tiles_per_head;
    const int c = COUNTS[head_idx * num_route_rows + (q_tile / kTilesPerRoute)];
    const int steps = (c > 0 && c <= capacity) ? (c * kSubBlocks) : 0;
    if (do_split && steps > chunk_steps) {
      const int ns = (steps + chunk_steps - 1) / chunk_steps;
      for (int s = 0; s < ns; ++s) {
        const int st0 = s * chunk_steps;
        const int len =
            ((st0 + chunk_steps) < steps) ? chunk_steps : (steps - st0);
        if (len > t0)
          ++c0;
        else if (len > t1)
          ++c1;
        else if (len > t2)
          ++c2;
        else
          ++c3;
      }
    } else {
      if (steps > t0)
        ++c0;
      else if (steps > t1)
        ++c1;
      else if (steps > t2)
        ++c2;
      else
        ++c3;
    }
  }
  s_b0[tid] = c0;
  s_b1[tid] = c1;
  s_b2[tid] = c2;
  s_b3[tid] = c3;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_b0[tid] += s_b0[tid + stride];
      s_b1[tid] += s_b1[tid + stride];
      s_b2[tid] += s_b2[tid + stride];
      s_b3[tid] += s_b3[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    s_offsets[0] = 0;
    s_offsets[1] = s_b0[0];
    s_offsets[2] = s_b0[0] + s_b1[0];
    s_offsets[3] = s_b0[0] + s_b1[0] + s_b2[0];
    meta_counters[1] =
        static_cast<uint32_t>(s_b0[0] + s_b1[0] + s_b2[0] + s_b3[0]);
  }
  __syncthreads();

  for (int base = 0; base < base_jobs; base += 256) {
    const int job = base + tid;
    if (job < base_jobs) {
      const int head_idx = job / q_tiles_per_head;
      const int q_tile = job % q_tiles_per_head;
      const int c =
          COUNTS[head_idx * num_route_rows + (q_tile / kTilesPerRoute)];
      const int steps = (c > 0 && c <= capacity) ? (c * kSubBlocks) : 0;
      if (do_split && steps > chunk_steps) {
        const int ns = (steps + chunk_steps - 1) / chunk_steps;
        const int part_base = atomicAdd(&s_partial_cursor, ns * CTA_Q);
        const int red_idx = atomicAdd(&s_reduce_cursor, kReduceItemsPerTile);
#pragma unroll
        for (int sub = 0; sub < kReduceItemsPerTile; ++sub) {
          reduce_list[red_idx + sub] =
              SplitReduceItem{head_idx, q_tile * CTA_Q + sub * 64,
                              part_base + sub * 64, CTA_Q, ns};
        }
        for (int s = 0; s < ns; ++s) {
          const int st0 = s * chunk_steps;
          const int st1 =
              ((st0 + chunk_steps) < steps) ? (st0 + chunk_steps) : steps;
          const int len = st1 - st0;
          const int b =
              (len > t0) ? 0 : ((len > t1) ? 1 : ((len > t2) ? 2 : 3));
          const int pos = atomicAdd(&s_offsets[b], 1);
          worklist[pos] =
              WorkItem{q_tile, head_idx, st0, st1, part_base + s * CTA_Q};
        }
      } else {
        const int b =
            (steps > t0) ? 0 : ((steps > t1) ? 1 : ((steps > t2) ? 2 : 3));
        const int pos = atomicAdd(&s_offsets[b], 1);
        worklist[pos] = WorkItem{q_tile, head_idx, 0, steps, -1};
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    meta_counters[2] = static_cast<uint32_t>(s_reduce_cursor);
  }
}

__global__ __launch_bounds__(256) void reduce_split_kv_kernel(
    const SplitReduceItem* __restrict__ reduce_list,
    const uint32_t* __restrict__ meta_counters,
    const float* __restrict__ partial_o, const float2* __restrict__ partial_md,
    maca_bfloat16* __restrict__ OUT, float* __restrict__ LSE, int N) {
  const int num_items = static_cast<int>(meta_counters[2]);
  if (num_items <= 0) return;

  const int tid = threadIdx.x;
  const int row_in_grp = tid >> 5;
  const int col4 = tid & 31;
  const int total_groups = num_items * 8;

  const float4* __restrict__ partial_o_f4 =
      reinterpret_cast<const float4*>(partial_o);
  uint64_t* __restrict__ out_u64 = reinterpret_cast<uint64_t*>(OUT);

  for (int grp = blockIdx.x; grp < total_groups; grp += gridDim.x) {
    const SplitReduceItem item = reduce_list[grp >> 3];
    const int q_sub = ((grp & 7) << 3) + row_in_grp;
    const int ns = item.num_splits;
    const int base_row = item.part_base + q_sub;
    const int stride = item.split_stride;

    float m_acc = -__builtin_inff();
    float d_acc = 0.0f;
    for (int s = 0; s < ns; ++s) {
      const float2 md = partial_md[base_row + s * stride];
      const float m_new = fmaxf(m_acc, md.x);
      const float scale_prev = (s == 0) ? 0.0f : __builtin_exp2f(m_acc - m_new);
      const float scale_curr = __builtin_exp2f(md.x - m_new);
      d_acc = d_acc * scale_prev + md.y * scale_curr;
      m_acc = m_new;
    }

    float4 o_acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < ns; ++s) {
      const int p_row = base_row + s * stride;
      const float2 md = partial_md[p_row];
      const float w = __builtin_exp2f(md.x - m_acc);
      const float4 op = partial_o_f4[static_cast<int64_t>(p_row) * 32 + col4];
      o_acc.x = __fmaf_rn(op.x, w, o_acc.x);
      o_acc.y = __fmaf_rn(op.y, w, o_acc.y);
      o_acc.z = __fmaf_rn(op.z, w, o_acc.z);
      o_acc.w = __fmaf_rn(op.w, w, o_acc.w);
    }

    const float safe_d = (d_acc > 0.0f) ? d_acc : 1.0f;
    const float inv_d = 1.0f / safe_d;
    const uint32_t lo = pack_bf16x2(o_acc.x * inv_d, o_acc.y * inv_d);
    const uint32_t hi = pack_bf16x2(o_acc.z * inv_d, o_acc.w * inv_d);
    const int64_t out_row =
        static_cast<int64_t>(item.head_idx) * static_cast<int64_t>(N) +
        item.q_row_start + q_sub;
    out_u64[out_row * 32 + col4] =
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    if (col4 == 0) {
      LSE[out_row] = (m_acc + __log2f(safe_d)) * kLn2;
    }
  }
}

// The public wrapper rejects invalid IDs. Keep unchecked device-side
// accesses in bounds as well, including calls made through the raw schema.
template <int BLOCK_SIZE>
__device__ __forceinline__ int kv_offset(const int32_t* ids, int step,
                                         int rows) {
  constexpr int parts = BLOCK_SIZE / kCtaKv;
  const int id = ids[step / parts];
  return (id >= 0 && id < rows ? id * BLOCK_SIZE : 0) + (step % parts) * kCtaKv;
}

template <int BLOCK_SIZE, int NUM_MMA_Q, bool FULL_UNROLL, bool NEGATIVE_SCALE,
          bool PERSISTENT, typename SmemT>
__device__ __forceinline__ void process_work_item(
    const WorkItem& item, SmemT& smem, const maca_bfloat16* __restrict__ Q,
    const maca_bfloat16* __restrict__ K, const maca_bfloat16* __restrict__ V,
    const int32_t* __restrict__ IDS, maca_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE, float* __restrict__ partial_o,
    float2* __restrict__ partial_md, int N, int capacity, float scale_log2) {
  constexpr int kWarpRows = NUM_MMA_Q * 16;
  constexpr int kCtaQ = kNumWarps * kWarpRows;
  constexpr bool kShareKvSmem = (sizeof(SmemT) == 16384);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;

  const int q_row_start = item.q_tile * kCtaQ;
  const int step_start = item.step_start;
  const int step_end = item.step_end;

  const int64_t head_elem_base =
      static_cast<int64_t>(item.head_idx) * static_cast<int64_t>(N) * kHeadDim;

  if (step_end <= step_start) {
    const uint4 zero4 = {0u, 0u, 0u, 0u};
    uint4* out_u4 = reinterpret_cast<uint4*>(
        OUT + head_elem_base + static_cast<int64_t>(q_row_start) * kHeadDim);
#pragma unroll
    for (int idx = tid; idx < kCtaQ * 16; idx += kNumThreads) {
      out_u4[idx] = zero4;
    }
    const int64_t head_lse_base =
        static_cast<int64_t>(item.head_idx) * static_cast<int64_t>(N);
    for (int idx = tid; idx < kCtaQ; idx += kNumThreads) {
      LSE[head_lse_base + q_row_start + idx] = -__builtin_inff();
    }
    return;
  }

  if constexpr (PERSISTENT) {
    __syncthreads();
  }

  uint32_t q_frag[NUM_MMA_Q][kMmaD][2];
  {
    uint64_t* w_smem =
        reinterpret_cast<uint64_t*>(&smem) + warp_id * (kWarpRows * 32);
    uint4* w_smem_u4 = reinterpret_cast<uint4*>(w_smem);
    const uint4* q_gmem_u4 = reinterpret_cast<const uint4*>(
        Q + head_elem_base +
        static_cast<int64_t>(q_row_start + warp_id * kWarpRows) * kHeadDim);
    const int c128 = lane & 15;
    const int r_sub = lane >> 4;
#pragma unroll
    for (int s = 0; s < 4 * NUM_MMA_Q; ++s) {
      const int row_local = s * 4 + r_sub;
      uint4 val = q_gmem_u4[row_local * 16 + c128];
      if (row_local & 1) {
        val = {val.z, val.w, val.x, val.y};
      }
      const int c128_swz = c128 ^ ((row_local & 15) >> 1);
      w_smem_u4[row_local * 16 + c128_swz] = val;
    }
    __syncthreads();

#pragma unroll
    for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
      const uint64_t* mq_smem = w_smem + (mq * 16 + r) * 32;
#pragma unroll
      for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
        const int col64 = 4 * mma_d + g;
        *reinterpret_cast<uint64_t*>(q_frag[mq][mma_d]) = mq_smem[col64 ^ r];
      }
    }
  }

  const int num_route_rows = N / BLOCK_SIZE;
  const int route_row = q_row_start / BLOCK_SIZE;
  const int64_t route_idx =
      static_cast<int64_t>(item.head_idx) * num_route_rows + route_row;
  const int32_t* __restrict__ row_ids =
      IDS + route_idx * static_cast<int64_t>(capacity);

  uint4 kv_ldg[4];

  int kv_start_curr =
      kv_offset<BLOCK_SIZE>(row_ids, step_start, num_route_rows);

  {
    const uint4* k_gmem_u4 = reinterpret_cast<const uint4*>(
        K + head_elem_base + static_cast<int64_t>(kv_start_curr) * kHeadDim);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ldg_b128_async(kv_ldg[i], k_gmem_u4 + i * kNumThreads + tid);
    }
  }

  __syncthreads();

  float o_frag[NUM_MMA_Q][kMmaD][4];
  float m_state[NUM_MMA_Q];
  float d_state[NUM_MMA_Q];
#pragma unroll
  for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
    m_state[mq] = -__builtin_inff();
    d_state[mq] = 0.0f;
#pragma unroll
    for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
      o_frag[mq][mma_d][0] = 0.0f;
      o_frag[mq][mma_d][1] = 0.0f;
      o_frag[mq][mma_d][2] = 0.0f;
      o_frag[mq][mma_d][3] = 0.0f;
    }
  }

  // Keep shared-memory indices in 32-bit registers.
  const uint32_t k_base_idx = static_cast<uint32_t>(r * 32);
  const uint32_t v_base_g = static_cast<uint32_t>(g * 16);
  const uint32_t v_write_base = static_cast<uint32_t>(
      (((tid >> 6) * 8 + ((tid & 15) >> 1)) * 4 + ((tid >> 4) & 3)) * 8);

#pragma unroll 1
  for (int step = step_start; step < step_end; ++step) {
    {
      uint4* k_smem_u4 = reinterpret_cast<uint4*>(smem.k_smem);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = i * kNumThreads + tid;
        const int row_k = idx >> 4;
        const int c128 = idx & 15;
        uint4 val = kv_ldg[i];
        if (row_k & 1) {
          val = {val.z, val.w, val.x, val.y};
        }
        k_smem_u4[row_k * 16 + (c128 ^ ((row_k & 15) >> 1))] = val;
      }
    }

    {
      const uint4* vp = reinterpret_cast<const uint4*>(
                            V + head_elem_base +
                            static_cast<int64_t>(kv_start_curr) * kHeadDim) +
                        ((tid >> 4) * 4) * 16 + (tid & 15);
      ldg_b128_async(kv_ldg[0], vp + 0 * 16);
      ldg_b128_async(kv_ldg[1], vp + 1 * 16);
      ldg_b128_async(kv_ldg[2], vp + 2 * 16);
      ldg_b128_async(kv_ldg[3], vp + 3 * 16);
    }

    int kv_start_next = 0;
    if (step + 1 < step_end) {
      const int next_step = step + 1;
      kv_start_next = kv_offset<BLOCK_SIZE>(row_ids, next_step, num_route_rows);
    }

    __syncthreads();

    __builtin_mxc_igroup_config(0, -1, -1, -1, -1, -1, -1, -1);

    float s_frag[NUM_MMA_Q][kMmaKv][4];
#pragma unroll
    for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
#pragma unroll
      for (int kv = 0; kv < kMmaKv; ++kv) {
        s_frag[mq][kv][0] = 0.0f;
        s_frag[mq][kv][1] = 0.0f;
        s_frag[mq][kv][2] = 0.0f;
        s_frag[mq][kv][3] = 0.0f;
      }
    }

    if constexpr (FULL_UNROLL) {
#pragma unroll
      for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
        const uint32_t col_swz = static_cast<uint32_t>((4 * mma_d + g) ^ r);
        Vec2u a_vecs[NUM_MMA_Q];
#pragma unroll
        for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
          a_vecs[mq] = {q_frag[mq][mma_d][0], q_frag[mq][mma_d][1]};
        }
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          const uint64_t kb =
              smem.k_smem[k_base_idx + kv * (16 * 32) + col_swz];
          const Vec2u b_vec = {static_cast<uint32_t>(kb),
                               static_cast<uint32_t>(kb >> 32)};
#pragma unroll
          for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
            const Vec4f acc = {s_frag[mq][kv][0], s_frag[mq][kv][1],
                               s_frag[mq][kv][2], s_frag[mq][kv][3]};
            const Vec4f res =
                __builtin_mxc_mma_16x16x16bf16(b_vec, a_vecs[mq], acc);
            s_frag[mq][kv][0] = res[0];
            s_frag[mq][kv][1] = res[1];
            s_frag[mq][kv][2] = res[2];
            s_frag[mq][kv][3] = res[3];
          }
        }
      }
    } else {
#pragma unroll 4
      for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
        const uint32_t col_swz = static_cast<uint32_t>((4 * mma_d + g) ^ r);
        Vec2u a_vecs[NUM_MMA_Q];
#pragma unroll
        for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
          a_vecs[mq] = {q_frag[mq][mma_d][0], q_frag[mq][mma_d][1]};
        }
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          const uint64_t kb =
              smem.k_smem[k_base_idx + kv * (16 * 32) + col_swz];
          const Vec2u b_vec = {static_cast<uint32_t>(kb),
                               static_cast<uint32_t>(kb >> 32)};
#pragma unroll
          for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
            const Vec4f acc = {s_frag[mq][kv][0], s_frag[mq][kv][1],
                               s_frag[mq][kv][2], s_frag[mq][kv][3]};
            const Vec4f res =
                __builtin_mxc_mma_16x16x16bf16(b_vec, a_vecs[mq], acc);
            s_frag[mq][kv][0] = res[0];
            s_frag[mq][kv][1] = res[1];
            s_frag[mq][kv][2] = res[2];
            s_frag[mq][kv][3] = res[3];
          }
        }
      }
    }

    if constexpr (kShareKvSmem) {
      __syncthreads();
    }

    {
      uint4* v_smem_u4 = reinterpret_cast<uint4*>(smem.v_smem);
      const int v_half4 = (tid & 1) << 2;
      const int v_swz_low = ((tid & 15) >> 1) & 3;
      const uint4 v0 = kv_ldg[0], v1 = kv_ldg[1], v2 = kv_ldg[2],
                  v3 = kv_ldg[3];
      uint32_t src_lo[4][2] = {
          {v0.x, v0.y}, {v1.x, v1.y}, {v2.x, v2.y}, {v3.x, v3.y}};
      uint32_t dst_lo[4][2];
      permute_64bx4(src_lo, dst_lo);
      v_smem_u4[v_write_base + ((v_half4 + 0) ^ v_swz_low)] = {
          dst_lo[0][0], dst_lo[0][1], dst_lo[1][0], dst_lo[1][1]};
      v_smem_u4[v_write_base + ((v_half4 + 1) ^ v_swz_low)] = {
          dst_lo[2][0], dst_lo[2][1], dst_lo[3][0], dst_lo[3][1]};

      uint32_t src_hi[4][2] = {
          {v0.z, v0.w}, {v1.z, v1.w}, {v2.z, v2.w}, {v3.z, v3.w}};
      uint32_t dst_hi[4][2];
      permute_64bx4(src_hi, dst_hi);
      v_smem_u4[v_write_base + ((v_half4 + 2) ^ v_swz_low)] = {
          dst_hi[0][0], dst_hi[0][1], dst_hi[1][0], dst_hi[1][1]};
      v_smem_u4[v_write_base + ((v_half4 + 3) ^ v_swz_low)] = {
          dst_hi[2][0], dst_hi[2][1], dst_hi[3][0], dst_hi[3][1]};
    }

    if (step + 1 < step_end) {
      const uint4* k_gmem_u4 = reinterpret_cast<const uint4*>(
          K + head_elem_base + static_cast<int64_t>(kv_start_next) * kHeadDim);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ldg_b128_async(kv_ldg[i], k_gmem_u4 + i * kNumThreads + tid);
      }
      kv_start_curr = kv_start_next;
    }

    __syncthreads();

    uint32_t p_bf16[NUM_MMA_Q][kMmaKv][2];
#pragma unroll
    for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
      if constexpr (!NEGATIVE_SCALE) {
        float raw_max = -__builtin_inff();
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          const float m01 = fmaxf(s_frag[mq][kv][0], s_frag[mq][kv][1]);
          const float m23 = fmaxf(s_frag[mq][kv][2], s_frag[mq][kv][3]);
          raw_max = fmaxf(raw_max, fmaxf(m01, m23));
        }
        raw_max = fmaxf(raw_max, __shfl_xor_sync(uint64_t(-1), raw_max, 32));
        raw_max = fmaxf(raw_max, __shfl_xor_sync(uint64_t(-1), raw_max, 16));

        if (step == step_start) {
          m_state[mq] = raw_max;
        } else if (raw_max > m_state[mq]) {
          const float alpha =
              __builtin_exp2f((m_state[mq] - raw_max) * scale_log2);
          d_state[mq] *= alpha;
#pragma unroll
          for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
            pk_mul_f32x2(&o_frag[mq][mma_d][0], alpha);
            pk_mul_f32x2(&o_frag[mq][mma_d][2], alpha);
          }
          m_state[mq] = raw_max;
        }

        const float neg_m_scaled = -(m_state[mq] * scale_log2);
        float row_sum = 0.0f;
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          float sc[4];
          pk_fma_f32x2(&sc[0], &s_frag[mq][kv][0], scale_log2, neg_m_scaled);
          pk_fma_f32x2(&sc[2], &s_frag[mq][kv][2], scale_log2, neg_m_scaled);
          const float p0 = __builtin_exp2f(sc[0]);
          const float p1 = __builtin_exp2f(sc[1]);
          const float p2 = __builtin_exp2f(sc[2]);
          const float p3 = __builtin_exp2f(sc[3]);
          row_sum += (p0 + p1) + (p2 + p3);
          p_bf16[mq][kv][0] = pack_bf16x2(p0, p1);
          p_bf16[mq][kv][1] = pack_bf16x2(p2, p3);
        }
        row_sum += __shfl_xor_sync(uint64_t(-1), row_sum, 32);
        row_sum += __shfl_xor_sync(uint64_t(-1), row_sum, 16);
        d_state[mq] += row_sum;
      } else {
        float tile_max = -__builtin_inff();
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          pk_mul_f32x2(&s_frag[mq][kv][0], scale_log2);
          pk_mul_f32x2(&s_frag[mq][kv][2], scale_log2);
          const float m01 = fmaxf(s_frag[mq][kv][0], s_frag[mq][kv][1]);
          const float m23 = fmaxf(s_frag[mq][kv][2], s_frag[mq][kv][3]);
          tile_max = fmaxf(tile_max, fmaxf(m01, m23));
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(uint64_t(-1), tile_max, 32));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(uint64_t(-1), tile_max, 16));

        if (step == step_start) {
          m_state[mq] = tile_max;
        } else if (tile_max > m_state[mq]) {
          const float alpha = __builtin_exp2f(m_state[mq] - tile_max);
          d_state[mq] *= alpha;
#pragma unroll
          for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
            pk_mul_f32x2(&o_frag[mq][mma_d][0], alpha);
            pk_mul_f32x2(&o_frag[mq][mma_d][2], alpha);
          }
          m_state[mq] = tile_max;
        }

        float row_sum = 0.0f;
#pragma unroll
        for (int kv = 0; kv < kMmaKv; ++kv) {
          const float p0 = __builtin_exp2f(s_frag[mq][kv][0] - m_state[mq]);
          const float p1 = __builtin_exp2f(s_frag[mq][kv][1] - m_state[mq]);
          const float p2 = __builtin_exp2f(s_frag[mq][kv][2] - m_state[mq]);
          const float p3 = __builtin_exp2f(s_frag[mq][kv][3] - m_state[mq]);
          row_sum += (p0 + p1) + (p2 + p3);
          p_bf16[mq][kv][0] = pack_bf16x2(p0, p1);
          p_bf16[mq][kv][1] = pack_bf16x2(p2, p3);
        }
        row_sum += __shfl_xor_sync(uint64_t(-1), row_sum, 32);
        row_sum += __shfl_xor_sync(uint64_t(-1), row_sum, 16);
        d_state[mq] += row_sum;
      }
    }

    __builtin_mxc_igroup_config(0, -1, -1, -1, -1, -1, -1, -1);

    if constexpr (FULL_UNROLL) {
#pragma unroll
      for (int kv = 0; kv < kMmaKv; ++kv) {
        Vec2u a_vecs[NUM_MMA_Q];
#pragma unroll
        for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
          a_vecs[mq] = {p_bf16[mq][kv][0], p_bf16[mq][kv][1]};
        }
#pragma unroll
        for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
          const uint32_t v_off = static_cast<uint32_t>((kv * 8 + mma_d) * 64) +
                                 v_base_g +
                                 static_cast<uint32_t>(r ^ ((mma_d & 3) << 1));
          const uint64_t vb = smem.v_smem[v_off];
          const Vec2u b_vec = {static_cast<uint32_t>(vb),
                               static_cast<uint32_t>(vb >> 32)};
#pragma unroll
          for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
            const Vec4f acc = {o_frag[mq][mma_d][0], o_frag[mq][mma_d][1],
                               o_frag[mq][mma_d][2], o_frag[mq][mma_d][3]};
            const Vec4f res =
                __builtin_mxc_mma_16x16x16bf16(b_vec, a_vecs[mq], acc);
            o_frag[mq][mma_d][0] = res[0];
            o_frag[mq][mma_d][1] = res[1];
            o_frag[mq][mma_d][2] = res[2];
            o_frag[mq][mma_d][3] = res[3];
          }
        }
      }
    } else {
#pragma unroll 2
      for (int kv = 0; kv < kMmaKv; ++kv) {
        Vec2u a_vecs[NUM_MMA_Q];
#pragma unroll
        for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
          a_vecs[mq] = {p_bf16[mq][kv][0], p_bf16[mq][kv][1]};
        }
#pragma unroll
        for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
          const uint32_t v_off = static_cast<uint32_t>((kv * 8 + mma_d) * 64) +
                                 v_base_g +
                                 static_cast<uint32_t>(r ^ ((mma_d & 3) << 1));
          const uint64_t vb = smem.v_smem[v_off];
          const Vec2u b_vec = {static_cast<uint32_t>(vb),
                               static_cast<uint32_t>(vb >> 32)};
#pragma unroll
          for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
            const Vec4f acc = {o_frag[mq][mma_d][0], o_frag[mq][mma_d][1],
                               o_frag[mq][mma_d][2], o_frag[mq][mma_d][3]};
            const Vec4f res =
                __builtin_mxc_mma_16x16x16bf16(b_vec, a_vecs[mq], acc);
            o_frag[mq][mma_d][0] = res[0];
            o_frag[mq][mma_d][1] = res[1];
            o_frag[mq][mma_d][2] = res[2];
            o_frag[mq][mma_d][3] = res[3];
          }
        }
      }
    }

    if constexpr (kShareKvSmem) {
      if (step + 1 < step_end) {
        __syncthreads();
      }
    }
  }

  if (item.partial_row_base >= 0) {
    float4* __restrict__ partial_o_f4 = reinterpret_cast<float4*>(partial_o);
#pragma unroll
    for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
      const int p_row =
          item.partial_row_base + warp_id * kWarpRows + mq * 16 + r;
      const float m_log2 =
          NEGATIVE_SCALE
              ? m_state[mq]
              : ((scale_log2 == 0.0f) ? 0.0f : (m_state[mq] * scale_log2));
      if (lane < 16) {
        partial_md[p_row] = {m_log2, d_state[mq]};
      }
#pragma unroll
      for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
        const int col4 = 4 * mma_d + g;
        partial_o_f4[static_cast<int64_t>(p_row) * 32 + col4] = {
            o_frag[mq][mma_d][0], o_frag[mq][mma_d][1], o_frag[mq][mma_d][2],
            o_frag[mq][mma_d][3]};
      }
    }
    return;
  }

  const int64_t head_lse_base =
      static_cast<int64_t>(item.head_idx) * static_cast<int64_t>(N);
  float inv_d[NUM_MMA_Q];
#pragma unroll
  for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
    const float safe_d = (d_state[mq] > 0.0f) ? d_state[mq] : 1.0f;
    inv_d[mq] = 1.0f / safe_d;
    const float m_log2 =
        NEGATIVE_SCALE
            ? m_state[mq]
            : ((scale_log2 == 0.0f) ? 0.0f : (m_state[mq] * scale_log2));
    if (lane < 16) {
      LSE[head_lse_base + q_row_start + warp_id * kWarpRows + mq * 16 + lane] =
          (m_log2 + __log2f(safe_d)) * kLn2;
    }
  }

  __syncthreads();
  {
    uint64_t* w_smem =
        reinterpret_cast<uint64_t*>(&smem) + warp_id * (kWarpRows * 32);
    uint4* w_smem_u4 = reinterpret_cast<uint4*>(w_smem);
#pragma unroll
    for (int mq = 0; mq < NUM_MMA_Q; ++mq) {
      uint64_t* mq_smem = w_smem + (mq * 16 + r) * 32;
      const float scale_o = inv_d[mq];
#pragma unroll
      for (int mma_d = 0; mma_d < kMmaD; ++mma_d) {
        pk_mul_f32x2(&o_frag[mq][mma_d][0], scale_o);
        pk_mul_f32x2(&o_frag[mq][mma_d][2], scale_o);
        const uint32_t lo =
            pack_bf16x2(o_frag[mq][mma_d][0], o_frag[mq][mma_d][1]);
        const uint32_t hi =
            pack_bf16x2(o_frag[mq][mma_d][2], o_frag[mq][mma_d][3]);
        const uint64_t packed64 =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        const int col64 = 4 * mma_d + g;
        mq_smem[col64 ^ r] = packed64;
      }
    }
    __syncthreads();

    uint4* out_gmem_u4 = reinterpret_cast<uint4*>(
        OUT + head_elem_base +
        static_cast<int64_t>(q_row_start + warp_id * kWarpRows) * kHeadDim);
    const int c128 = lane & 15;
    const int r_sub = lane >> 4;
#pragma unroll
    for (int s = 0; s < 4 * NUM_MMA_Q; ++s) {
      const int row_local = s * 4 + r_sub;
      const int c128_swz = c128 ^ ((row_local & 15) >> 1);
      uint4 val = w_smem_u4[row_local * 16 + c128_swz];
      if (row_local & 1) {
        val = {val.z, val.w, val.x, val.y};
      }
      out_gmem_u4[row_local * 16 + c128] = val;
    }
  }
}

template <int BLOCK_SIZE, int NUM_MMA_Q, bool FULL_UNROLL, bool NEGATIVE_SCALE>
__global__ __launch_bounds__(kNumThreads) void vsa_direct_kernel(
    const maca_bfloat16* __restrict__ Q, const maca_bfloat16* __restrict__ K,
    const maca_bfloat16* __restrict__ V, const int32_t* __restrict__ IDS,
    const int32_t* __restrict__ COUNTS, maca_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE, int N, int capacity, float scale_log2) {
  __shared__ SharedStorage32K smem;
  constexpr int kCtaQ = kNumWarps * NUM_MMA_Q * 16;
  constexpr int kSubBlocks = BLOCK_SIZE / kCtaKv;
  const int q_tile = blockIdx.x;
  const int head_idx = blockIdx.y;
  const int num_route_rows = N / BLOCK_SIZE;
  const int route_row = (q_tile * kCtaQ) / BLOCK_SIZE;
  const int count =
      COUNTS[static_cast<int64_t>(head_idx) * num_route_rows + route_row];
  WorkItem item{q_tile, head_idx, 0,
                (count > 0 && count <= capacity ? count * kSubBlocks : 0), -1};
  process_work_item<BLOCK_SIZE, NUM_MMA_Q, FULL_UNROLL, NEGATIVE_SCALE, false>(
      item, smem, Q, K, V, IDS, OUT, LSE, nullptr, nullptr, N, capacity,
      scale_log2);
}

template <int BLOCK_SIZE, int NUM_MMA_Q, bool FULL_UNROLL, bool USE_16K_SMEM,
          int PERSISTENT_CTAS, bool NEGATIVE_SCALE>
__global__ __launch_bounds__(kNumThreads) void vsa_persistent_kernel(
    const maca_bfloat16* __restrict__ Q, const maca_bfloat16* __restrict__ K,
    const maca_bfloat16* __restrict__ V, const int32_t* __restrict__ IDS,
    maca_bfloat16* __restrict__ OUT, float* __restrict__ LSE,
    const WorkItem* __restrict__ worklist, uint32_t* __restrict__ meta_counters,
    float* __restrict__ partial_o, float2* __restrict__ partial_md, int N,
    int capacity, float scale_log2) {
  using SmemT = typename std::conditional<USE_16K_SMEM, SharedStorage16K,
                                          SharedStorage32K>::type;
  __shared__ SmemT smem;
  uint32_t* s_next_ptr = reinterpret_cast<uint32_t*>(&smem);

  const uint32_t total_work = meta_counters[1];
  uint32_t idx = blockIdx.x;
  while (idx < total_work) {
    const WorkItem item = worklist[idx];
    process_work_item<BLOCK_SIZE, NUM_MMA_Q, FULL_UNROLL, NEGATIVE_SCALE, true>(
        item, smem, Q, K, V, IDS, OUT, LSE, partial_o, partial_md, N, capacity,
        scale_log2);

    __syncthreads();
    if (threadIdx.x == 0) {
      *s_next_ptr = static_cast<uint32_t>(PERSISTENT_CTAS) +
                    atomicAdd(&meta_counters[0], 1u);
    }
    __syncthreads();
    idx = *s_next_ptr;
    // Every wave must read the cursor before the next tile reuses its LDS.
    __syncthreads();
  }
}

template <int BLOCK_SIZE, int NUM_MMA_Q, bool FULL_UNROLL, bool NEGATIVE_SCALE>
mcError_t dispatch_vsa(const maca_bfloat16* q, const maca_bfloat16* k,
                       const maca_bfloat16* v, const int32_t* ids,
                       const int32_t* counts, maca_bfloat16* out, float* lse,
                       int total_heads, int n, int capacity, float scale_log2,
                       const torch::stable::Tensor& query, mcStream_t stream) {
  constexpr int kCtaQ = kNumWarps * NUM_MMA_Q * 16;
  const int q_tiles_per_head = n / kCtaQ;
  const int base_jobs = total_heads * q_tiles_per_head;

  if (base_jobs <= 64 && n <= 2048) {
    dim3 grid(q_tiles_per_head, total_heads, 1);
    dim3 block(kNumThreads, 1, 1);
    vsa_direct_kernel<BLOCK_SIZE, NUM_MMA_Q, FULL_UNROLL, NEGATIVE_SCALE>
        <<<grid, block, 0, stream>>>(q, k, v, ids, counts, out, lse, n,
                                     capacity, scale_log2);
    return mcGetLastError();
  }

  // Per-launch tensors use the current stream's allocator. A process-wide
  // workspace would let concurrent requests overwrite one another's queue.
  const int max_work = std::max(base_jobs * 8, 65536);
  const int max_reduce = base_jobs * (kCtaQ / 64);
  const int max_steps = capacity * (BLOCK_SIZE / kCtaKv);
  const int max_rows = static_cast<int>(std::min<int64_t>(
      kMaxPartialRows, int64_t{base_jobs} * kCtaQ * ((max_steps + 15) / 16)));
  auto allocate = [&](int64_t bytes) {
    return torch::stable::empty({bytes}, torch::headeronly::ScalarType::Byte,
                                std::nullopt, query.device());
  };
  auto counters = allocate(3 * sizeof(uint32_t));
  auto items = allocate(max_work * sizeof(WorkItem));
  auto reductions = allocate(max_reduce * sizeof(SplitReduceItem));
  auto partials = allocate(int64_t{max_rows} * kHeadDim * sizeof(float));
  auto stats = allocate(max_rows * sizeof(float2));
  auto* meta = static_cast<uint32_t*>(counters.data_ptr());
  auto* work = static_cast<WorkItem*>(items.data_ptr());
  auto* reduce = static_cast<SplitReduceItem*>(reductions.data_ptr());

  build_schedule_kernel<BLOCK_SIZE, kCtaQ><<<1, 256, 0, stream>>>(
      counts, work, reduce, meta, total_heads, q_tiles_per_head, n / BLOCK_SIZE,
      capacity, max_work, max_rows, max_reduce);
  auto err = mcGetLastError();
  if (err != mcSuccess) return err;

  vsa_persistent_kernel<BLOCK_SIZE, NUM_MMA_Q, FULL_UNROLL, false,
                        kPersistentCtas, NEGATIVE_SCALE>
      <<<kPersistentCtas, kNumThreads, 0, stream>>>(
          q, k, v, ids, out, lse, work, meta,
          static_cast<float*>(partials.data_ptr()),
          static_cast<float2*>(stats.data_ptr()), n, capacity, scale_log2);

  err = mcGetLastError();
  if (err != mcSuccess) return err;
  reduce_split_kv_kernel<<<kNumCus, 256, 0, stream>>>(
      reduce, meta, static_cast<float*>(partials.data_ptr()),
      static_cast<float2*>(stats.data_ptr()), out, lse, n);

  return mcGetLastError();
}

}  // namespace

void metax_vsa_forward(
    torch::stable::Tensor& output, torch::stable::Tensor& lse,
    const torch::stable::Tensor& query, const torch::stable::Tensor& key,
    const torch::stable::Tensor& value, const torch::stable::Tensor& indices,
    const torch::stable::Tensor& counts, int64_t block_size, double scale) {
  using torch::headeronly::ScalarType;
  using torch::stable::Tensor;
  STD_TORCH_CHECK(block_size == 64 || block_size == 128,
                  "Invalid VSA block size");
  STD_TORCH_CHECK(query.dim() == 3 && query.size(2) == kHeadDim &&
                      query.numel() > 0 && query.numel() < (1LL << 31) &&
                      query.size(1) % block_size == 0,
                  "Expected full [H,N,128] tiles");
  const int total_heads = query.size(0);
  const int n = query.size(1);
  const int rows = n / block_size;
  auto check = [&](const Tensor& x, ScalarType type) {
    STD_TORCH_CHECK(x.is_cuda() && x.is_contiguous() &&
                        x.get_device_index() == query.get_device_index() &&
                        x.scalar_type() == type,
                    "Invalid VSA dtype, device or layout");
  };
  for (const Tensor* t :
       {&query, &key, &value, static_cast<const Tensor*>(&output)}) {
    check(*t, ScalarType::BFloat16);
    STD_TORCH_CHECK(t->dim() == 3 && t->size(0) == total_heads &&
                        t->size(1) == n && t->size(2) == kHeadDim &&
                        reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                    "VSA needs matching 16-byte aligned BF16 tensors");
  }
  check(lse, ScalarType::Float);
  check(indices, ScalarType::Int);
  check(counts, ScalarType::Int);
  STD_TORCH_CHECK(
      lse.dim() == 2 && lse.size(0) == total_heads && lse.size(1) == n,
      "Invalid LSE shape");
  STD_TORCH_CHECK(indices.dim() == 3 && indices.size(0) == total_heads &&
                      indices.size(1) == rows && indices.size(2) > 0 &&
                      indices.size(2) <= rows &&
                      indices.numel() < (1LL << 31) && counts.dim() == 2 &&
                      counts.size(0) == total_heads && counts.size(1) == rows,
                  "Invalid VSA routing shapes");
  const int capacity = indices.size(2);
  const float scale_log2 = static_cast<float>(scale * 1.4426950408889634);
  STD_TORCH_CHECK(std::isfinite(scale_log2), "Invalid VSA scale");
  const torch::stable::accelerator::DeviceGuard guard(query.get_device_index());
  STD_TORCH_CHECK(std::strstr(get_device_prop()->name, "C550") != nullptr,
                  "VSA requires a C550 device");
  auto stream = reinterpret_cast<mcStream_t>(
      get_current_cuda_stream(query.get_device_index()));
  const auto* qp = static_cast<const maca_bfloat16*>(query.data_ptr());
  const auto* kp = static_cast<const maca_bfloat16*>(key.data_ptr());
  const auto* vp = static_cast<const maca_bfloat16*>(value.data_ptr());
  const auto* ids = static_cast<const int32_t*>(indices.data_ptr());
  const auto* nums = static_cast<const int32_t*>(counts.data_ptr());
  auto* op = static_cast<maca_bfloat16*>(output.data_ptr());
  auto* logsum = static_cast<float*>(lse.data_ptr());
  mcError_t err;

  if (block_size == 64) {
    err = (scale_log2 < 0.0f)
              ? dispatch_vsa<64, 1, true, true>(
                    qp, kp, vp, ids, nums, op, logsum, total_heads, n, capacity,
                    scale_log2, query, stream)
              : dispatch_vsa<64, 1, true, false>(
                    qp, kp, vp, ids, nums, op, logsum, total_heads, n, capacity,
                    scale_log2, query, stream);
  } else {
    err = (scale_log2 < 0.0f)
              ? dispatch_vsa<128, 2, false, true>(
                    qp, kp, vp, ids, nums, op, logsum, total_heads, n, capacity,
                    scale_log2, query, stream)
              : dispatch_vsa<128, 2, false, false>(
                    qp, kp, vp, ids, nums, op, logsum, total_heads, n, capacity,
                    scale_log2, query, stream);
  }
  STD_TORCH_CHECK(err == mcSuccess,
                  "VSA launch failed: ", mcGetErrorString(err));
}
