// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "formats.h"

namespace crucible::nemochonk::kernels::vision {
using GemmFloat8 = float __attribute__((ext_vector_type(8)));
using GemmShort16 = short __attribute__((ext_vector_type(16)));
using GemmWords = uint32_t __attribute__((ext_vector_type(4)));

// C[M][N] = A[M][K] W[N][K]^T with BF16 inputs, FP32 WMMA accumulation in
// ascending k and an RNE BF16 store. N must be a multiple of kGemmN and K of
// kGemmK; rows past M are clamped on load and skipped on store.
template <int FM, int FN, int KS> struct GemmShape {
  static constexpr int m = 2 * FM * 16, n = 4 * FN * 16, k = KS, pitch = KS + 8;
  static constexpr int a_loads = m * (KS / 8) / 256, w_loads = n * (KS / 8) / 256;
  struct Stage {
    uint16_t a[m][pitch];
    uint16_t w[n][pitch];
  };
};
inline constexpr int kGemmGroup = 8;

__device__ __forceinline__ GemmShort16 GemmOperand(const uint16_t* row) {
  const GemmWords pair[2] = {reinterpret_cast<const GemmWords*>(row)[0], reinterpret_cast<const GemmWords*>(row)[1]};
  return __builtin_bit_cast(GemmShort16, pair);
}

// Consecutive blocks walk kGemmGroup row tiles of one column tile, so the
// blocks in flight share that weight panel in L2.
__device__ __forceinline__ int2 GemmTile(int m_tiles, int n_tiles, int group_rows) {
  const int span = group_rows * n_tiles, group = blockIdx.x / span, first = group * group_rows;
  const int rows = min(group_rows, m_tiles - first), local = blockIdx.x % span;
  return {first + local % rows, local / rows};
}

template <int FM, int FN, int KS, int STAGES>
__global__ void __launch_bounds__(256) GemmKernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ w,
                                                 uint16_t* __restrict__ c, int m, int n, int k, int ldc, int group_rows) {
  using S = GemmShape<FM, FN, KS>;
  __shared__ typename S::Stage stages[STAGES];
  constexpr int a_loads = S::a_loads, w_loads = S::w_loads, chunks = KS / 8;
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const int2 tile = GemmTile((m + S::m - 1) / S::m, n / S::n, group_rows);
  const int m0 = tile.x * S::m, n0 = tile.y * S::n;
  const int wr = (wave >> 2) * FM * 16, wc = (wave & 3) * FN * 16;
  const uint16_t* a_src[a_loads];
  const uint16_t* w_src[w_loads];
#pragma unroll
  for (int i = 0; i < a_loads; ++i) {
    const int chunk = t + i * 256;
    a_src[i] = a + size_t(min(m0 + chunk / chunks, m - 1)) * k + (chunk % chunks) * 8;
  }
#pragma unroll
  for (int i = 0; i < w_loads; ++i) {
    const int chunk = t + i * 256;
    w_src[i] = w + size_t(n0 + chunk / chunks) * k + (chunk % chunks) * 8;
  }
  GemmWords a_next[a_loads], w_next[w_loads];
  auto fetch = [&](int j) {
#pragma unroll
    for (int i = 0; i < a_loads; ++i) a_next[i] = *reinterpret_cast<const GemmWords*>(a_src[i] + j);
#pragma unroll
    for (int i = 0; i < w_loads; ++i) w_next[i] = *reinterpret_cast<const GemmWords*>(w_src[i] + j);
  };
  auto put = [&](typename S::Stage& s) {
#pragma unroll
    for (int i = 0; i < a_loads; ++i) {
      const int chunk = t + i * 256;
      *reinterpret_cast<GemmWords*>(&s.a[chunk / chunks][(chunk % chunks) * 8]) = a_next[i];
    }
#pragma unroll
    for (int i = 0; i < w_loads; ++i) {
      const int chunk = t + i * 256;
      *reinterpret_cast<GemmWords*>(&s.w[chunk / chunks][(chunk % chunks) * 8]) = w_next[i];
    }
  };
  GemmFloat8 acc[FM][FN] = {};
  fetch(0);
  put(stages[0]);
  __syncthreads();
  for (int j = 0; j < k; j += KS) {
    const auto& s = stages[STAGES == 2 ? (j / KS) & 1 : 0];
    if (j + KS < k) fetch(j + KS);
#pragma unroll
    for (int kk = 0; kk < KS; kk += 16) {
      GemmShort16 af[FM];
#pragma unroll
      for (int fm = 0; fm < FM; ++fm) af[fm] = GemmOperand(&s.a[wr + fm * 16 + (lane & 15)][kk]);
#pragma unroll
      for (int fn = 0; fn < FN; ++fn) {
        const GemmShort16 bf = GemmOperand(&s.w[wc + fn * 16 + (lane & 15)][kk]);
#pragma unroll
        for (int fm = 0; fm < FM; ++fm)
          acc[fm][fn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[fm], bf, acc[fm][fn]);
      }
    }
    if constexpr (STAGES == 1) __syncthreads();
    if (j + KS < k) put(stages[STAGES == 2 ? ((j / KS) & 1) ^ 1 : 0]);
    __syncthreads();
  }
#pragma unroll
  for (int fm = 0; fm < FM; ++fm)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = m0 + wr + fm * 16 + 2 * i + (lane >> 4);
      if (row >= m) continue;
#pragma unroll
      for (int fn = 0; fn < FN; ++fn) c[size_t(row) * ldc + n0 + wc + fn * 16 + (lane & 15)] = format::Bfloat(acc[fm][fn][i]);
    }
}

template <int FM, int FN, int KS, int STAGES>
inline hipError_t GemmWith(const uint16_t* a, const uint16_t* w, uint16_t* c, int m, int n, int k, int ldc, int group_rows,
                           hipStream_t stream) {
  using S = GemmShape<FM, FN, KS>;
  if (n % S::n || k % S::k) return hipErrorInvalidValue;
  GemmKernel<FM, FN, KS, STAGES><<<(m + S::m - 1) / S::m * (n / S::n), 256, 0, stream>>>(a, w, c, m, n, k, ldc, group_rows);
  return hipGetLastError();
}

inline hipError_t Gemm(const uint16_t* a, const uint16_t* w, uint16_t* c, int m, int n, int k, int ldc,
                       hipStream_t stream) {
  return GemmWith<4, 4, 64, 1>(a, w, c, m, n, k, ldc, kGemmGroup, stream);
}
}  // namespace crucible::nemochonk::kernels::vision
