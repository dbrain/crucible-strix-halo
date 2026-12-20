// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include "formats.h"

namespace crucible::nemochonk::kernels::vision {
using AttnFloat8 = float __attribute__((ext_vector_type(8)));
using AttnShort16 = short __attribute__((ext_vector_type(16)));
using AttnWords = uint32_t __attribute__((ext_vector_type(4)));
inline constexpr int kVisionHeadDim = 128, kKeys = 32;

__host__ __device__ constexpr int ValuePitch(int n) { return (n + 63) / 64 * 64; }

// Rows are padded by 16 bytes so the 16 lanes of a WMMA operand read
// spread over the LDS banks.
struct AttentionTile {
  uint16_t k[kKeys][kVisionHeadDim + 8];
  uint16_t vt[kVisionHeadDim][kKeys + 8];
};

__device__ __forceinline__ AttnShort16 AttnOperand(const uint16_t* row) {
  const AttnWords pair[2] = {reinterpret_cast<const AttnWords*>(row)[0], reinterpret_cast<const AttnWords*>(row)[1]};
  return __builtin_bit_cast(AttnShort16, pair);
}

// Lane i reads lane i ^ 16 without an LDS round trip.
__device__ __forceinline__ float Partner(float x) {
  const int v = __float_as_int(x);
  return __int_as_float(__builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ uint32_t PackBf(float lo, float hi) {
  return uint32_t(format::Bfloat(lo)) | uint32_t(format::Bfloat(hi)) << 16;
}

// v [n][heads * 128] -> vt [head][128][ValuePitch(n)], zero past n.
// Grid: (ValuePitch(n) / 64, heads), Block: 256.
__global__ void __launch_bounds__(256) TransposeValuesKernel(const uint16_t* __restrict__ v, int n, int heads,
                                                            uint16_t* __restrict__ vt) {
  __shared__ uint16_t tile[64][kVisionHeadDim + 2];
  const int base = blockIdx.x * 64, hidden = heads * kVisionHeadDim, pitch = ValuePitch(n);
  for (int i = threadIdx.x; i < 64 * kVisionHeadDim / 2; i += 256) {
    const int r = i / (kVisionHeadDim / 2), d = (i % (kVisionHeadDim / 2)) * 2;
    const uint32_t pair = base + r < n
        ? *reinterpret_cast<const uint32_t*>(v + size_t(base + r) * hidden + blockIdx.y * kVisionHeadDim + d) : 0u;
    tile[r][d] = uint16_t(pair);
    tile[r][d + 1] = uint16_t(pair >> 16);
  }
  __syncthreads();
  uint16_t* dst = vt + size_t(blockIdx.y) * kVisionHeadDim * pitch + base;
  for (int i = threadIdx.x; i < kVisionHeadDim * 64 / 2; i += 256) {
    const int d = i / 32, r = (i % 32) * 2;
    *reinterpret_cast<uint32_t*>(dst + size_t(d) * pitch + r) = uint32_t(tile[r][d]) | uint32_t(tile[r + 1][d]) << 16;
  }
}

// Bidirectional attention: q, k [n][heads * 128] BF16, vt from
// TransposeValuesKernel, out [n][heads * 128] BF16 (RNE). Each wave owns 16
// queries and computes S^T = K Q^T and O^T = V^T P^T, so a lane's
// accumulator column is one query and the online softmax state stays in
// that lane and its partner lane ^ 16. P is rounded to BF16 for the second
// product, and l sums the rounded P.
// Grid: (ceil(n / (16 * WAVES)), heads), Block: 32 * WAVES.
template <int WAVES, int STEP>
__global__ void __launch_bounds__(32 * WAVES) FlashAttention(const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ vt, int n, int heads, uint16_t* __restrict__ out) {
  __shared__ AttentionTile tiles[2];
  constexpr int threads = 32 * WAVES;
  const int lane = threadIdx.x & 31, col = lane & 15, half = lane >> 4;
  const int query = blockIdx.x * 16 * WAVES + (threadIdx.x >> 5) * 16 + col;
  const int hidden = heads * kVisionHeadDim, pitch = ValuePitch(n);
  q += blockIdx.y * kVisionHeadDim;
  k += blockIdx.y * kVisionHeadDim;
  vt += size_t(blockIdx.y) * kVisionHeadDim * pitch;
  AttnShort16 qf[kVisionHeadDim / 16];
#pragma unroll
  for (int c = 0; c < kVisionHeadDim / 16; ++c) qf[c] = AttnOperand(q + size_t(min(query, n - 1)) * hidden + c * 16);
  constexpr float kLog2e = 1.4426950408889634f;
  const float scale = kLog2e / std::sqrt(float(kVisionHeadDim));
  AttnFloat8 o[kVisionHeadDim / 16] = {};
  float m = -INFINITY, l = 0.f;
  constexpr int chunks = kKeys * kVisionHeadDim / 8 / threads;
  AttnWords kn[chunks], vn[chunks];
  auto fetch = [&](int base) {
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
      const int i = threadIdx.x + j * threads;
      const int r = i / (kVisionHeadDim / 8), d = (i % (kVisionHeadDim / 8)) * 8;
      kn[j] = base + r < n ? *reinterpret_cast<const AttnWords*>(k + size_t(base + r) * hidden + d) : AttnWords{0, 0, 0, 0};
      const int vd = i / (kKeys / 8), vr = (i % (kKeys / 8)) * 8;
      vn[j] = *reinterpret_cast<const AttnWords*>(vt + size_t(vd) * pitch + base + vr);
    }
  };
  auto put = [&](AttentionTile& t) {
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
      const int i = threadIdx.x + j * threads;
      *reinterpret_cast<AttnWords*>(&t.k[i / (kVisionHeadDim / 8)][(i % (kVisionHeadDim / 8)) * 8]) = kn[j];
      *reinterpret_cast<AttnWords*>(&t.vt[i / (kKeys / 8)][(i % (kKeys / 8)) * 8]) = vn[j];
    }
  };
  fetch(0);
  put(tiles[0]);
  __syncthreads();
  for (int base = 0; base < n; base += kKeys) {
    const AttentionTile& tile = tiles[(base / kKeys) & 1];
    if (base + kKeys < n) fetch(base + kKeys);
    {
      constexpr int kb = 0;
      AttnFloat8 s[STEP] = {};
#pragma unroll
      for (int c = 0; c < kVisionHeadDim / 16; ++c)
#pragma unroll
        for (int j = 0; j < STEP; ++j)
          s[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(AttnOperand(&tile.k[kb + 16 * j + col][c * 16]), qf[c], s[j]);
      float peak = -INFINITY;
#pragma unroll
      for (int j = 0; j < STEP; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s[j][i] = base + kb + 16 * j + 2 * i + half < n ? s[j][i] * scale : -INFINITY;
          peak = fmaxf(peak, s[j][i]);
        }
      peak = fmaxf(m, fmaxf(peak, Partner(peak)));
      const float alpha = exp2f(m - peak);
      float sum = 0.f;
      AttnShort16 pf[STEP];
#pragma unroll
      for (int j = 0; j < STEP; ++j) {
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float p = format::Expand(format::Bfloat(exp2f(s[j][i] - peak)));
          sum += p;
          const float other = Partner(p);
          w[i] = half ? PackBf(other, p) : PackBf(p, other);
        }
        pf[j] = __builtin_bit_cast(AttnShort16, w);
      }
      l = l * alpha + sum + Partner(sum);
      m = peak;
      if (__builtin_amdgcn_ballot_w32(alpha != 1.f))
#pragma unroll
        for (int db = 0; db < kVisionHeadDim / 16; ++db) o[db] *= alpha;
#pragma unroll
      for (int db = 0; db < kVisionHeadDim / 16; ++db) {
#pragma unroll
        for (int j = 0; j < STEP; ++j)
          o[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(AttnOperand(&tile.vt[db * 16 + col][kb + 16 * j]), pf[j], o[db]);
      }
    }
    if (base + kKeys < n) put(tiles[((base / kKeys) & 1) ^ 1]);
    __syncthreads();
  }
  if (query >= n) return;
  const float inv = 1.f / l;
  uint16_t* row = out + size_t(query) * hidden + blockIdx.y * kVisionHeadDim;
#pragma unroll
  for (int db = 0; db < kVisionHeadDim / 16; ++db)
#pragma unroll
    for (int i = 0; i < 8; ++i) row[db * 16 + 2 * i + half] = format::Bfloat(o[db][i] * inv);
}

template <int WAVES = 8, int STEP = kKeys / 16>
inline hipError_t Attention(const uint16_t* q, const uint16_t* k, const uint16_t* vt, int n, int heads, uint16_t* out,
                            hipStream_t stream) {
  FlashAttention<WAVES, STEP><<<dim3((n + 16 * WAVES - 1) / (16 * WAVES), heads), 32 * WAVES, 0, stream>>>(q, k, vt, n, heads,
                                                                                                       out);
  return hipGetLastError();
}

inline hipError_t TransposeValues(const uint16_t* v, int n, int heads, uint16_t* vt, hipStream_t stream) {
  TransposeValuesKernel<<<dim3(ValuePitch(n) / 64, heads), 256, 0, stream>>>(v, n, heads, vt);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::vision
