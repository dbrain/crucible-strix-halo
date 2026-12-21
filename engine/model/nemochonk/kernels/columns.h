// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "g32.h"

namespace crucible::nemochonk::kernels::g64 {
// Column-major copy of a Q5 down projection. Its input is a squared ReLU, so a
// decode step skips the weights of every column that is zero in all its rows.
struct Columns {
  const uint16_t* codes = nullptr;   // [k][n/4], low four bits of four rows
  const uint8_t* signs = nullptr;    // [k][n/8], fifth bit of eight rows
  const uint16_t* scales = nullptr;  // [k/32][n]
  int n = 0, k = 0;
  int rows = 0;                      // Widest decode step that reads this copy.
};

inline constexpr int kColumnRows = 4;        // Widest decode step with a column path.
inline constexpr int kColumnTile = 128;      // Output columns per workgroup.
inline constexpr int kColumnWaves = 16;

inline constexpr size_t ColumnBytes(size_t n, size_t k) { return n * k / 2 + n * k / 8 + n * k / 16; }

__global__ void PackColumnCodes(Matrix a, uint32_t* codes, uint8_t* signs) {
  const unsigned group = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
  if (group >= unsigned(a.n / 8)) return;
  unsigned low = 0, high = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const Block<5> block(a, group * 8 + r, col & ~15u);
    const unsigned code = unsigned(int(block.Value(col & 15)));
    low |= (code & 15) << (4 * r);
    high |= ((code >> 4) & 1) << r;
  }
  const size_t index = size_t(col) * (a.n / 8) + group;
  codes[index] = low;
  signs[index] = uint8_t(high);
}

__global__ void PackColumnScales(Matrix a, uint16_t* scales) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x, group = blockIdx.y;
  if (row < unsigned(a.n)) scales[size_t(group) * a.n + row] = a.scales[row * (a.k / 32) + group];
}

inline hipError_t PackColumns(Matrix a, uint8_t* dst, int rows, Columns& out) {
  if (rows < 1 || rows > kColumnRows || a.bits != 5 || a.row_major || a.n % kColumnTile || a.k % 1024) return hipErrorInvalidValue;
  const size_t count = size_t(a.n) * a.k;
  auto* codes = reinterpret_cast<uint32_t*>(dst);
  auto* signs = dst + count / 2;
  auto* scales = reinterpret_cast<uint16_t*>(signs + count / 8);
  PackColumnCodes<<<dim3((a.n / 8 + 127) / 128, a.k), 128>>>(a, codes, signs);
  PackColumnScales<<<dim3((a.n + 255) / 256, a.k / 32), 256>>>(a, scales);
  out = {reinterpret_cast<const uint16_t*>(codes), signs, scales, a.n, a.k, rows};
  return hipGetLastError();
}

// Same bits as LowDot: wave w computes the sums of its lanes w and w+16, in the
// same block order and FMA chains, and the last stage adds them in the order of
// linear::Sum. A skipped term is fmaf(w, 0, p) == p.
template <int Rows>
__global__ void __launch_bounds__(512) ColumnDecode(Columns a, const float* __restrict__ x, float* __restrict__ y) {
  static_assert(Rows >= 1 && Rows <= kColumnRows);
  __shared__ float tile[kColumnWaves][Rows * kColumnTile];
  const unsigned t = threadIdx.x, lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t / 32);
  const unsigned row = blockIdx.x * kColumnTile + lane * 4;
  struct Input {
    float v[Rows];
  };
  // Lanes 0..15 hold one 16-column block, lanes 16..31 the wave's next one.
  auto load = [&](unsigned base) {
    Input in;
#pragma unroll
    for (int r = 0; r < Rows; ++r) in.v[r] = x[r * a.k + base + (lane >> 4) * 512 + (lane & 15)];
    return in;
  };
  float total[Rows][4] = {};
#pragma unroll 1
  for (unsigned half = 0; half < 2; ++half) {
    const unsigned first = (wave + half * kColumnWaves) * 16;
    float sum[Rows][4] = {};
    Input next = load(first);
#pragma unroll 1
    for (unsigned base = first; base < unsigned(a.k); base += 1024) {
      const Input in = next;
      if (base + 1024 < unsigned(a.k)) next = load(base + 1024);
      unsigned need = 0;
#pragma unroll
      for (int r = 0; r < Rows; ++r) need |= unsigned(__ballot(in.v[r] != 0.f));
      // All loads are issued before the first one is used.
      uint2 raw[2] = {};
      unsigned code[32], sign[32];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (!((need >> (16 * b)) & 0xffff)) continue;
        raw[b] = *reinterpret_cast<const uint2*>(a.scales + size_t((base + b * 512) / 32) * a.n + row);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        code[i] = sign[i] = 0;
        if (!((need >> i) & 1)) continue;
        const size_t col = base + (i >> 4) * 512 + (i & 15);
        code[i] = (a.codes + col * (a.n / 4))[row / 4];
        sign[i] = (a.signs + col * (a.n / 8))[row / 8];
      }
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (!((need >> (16 * b)) & 0xffff)) continue;
        auto chain = [&](int c, float (&p)[Rows][4]) {
#pragma unroll
          for (int i = 16 * b + c; i < 16 * b + 16; i += 4) {
            if (!((need >> i) & 1)) continue;
            // Keeps the unpack in this branch; hoisted, it overflows the registers.
            unsigned low = code[i], high = sign[i];
            asm volatile("" : "+v"(low), "+v"(high));
            high >>= row & 4;
            float v[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r)
              v[r] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(in.v[r]), i));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const unsigned bits = ((low >> (4 * q)) & 15) | (((high >> q) & 1) << 4);
              const float w = float(int(bits << 27) >> 27);
#pragma unroll
              for (int r = 0; r < Rows; ++r) p[r][q] = fmaf(w, v[r], p[r][q]);
            }
          }
        };
        float left[Rows][4] = {}, right[Rows][4] = {}, part[Rows][4] = {};
        const float scale[4] = {format::Expand(raw[b].x), format::Expand(raw[b].x >> 16), format::Expand(raw[b].y),
                                format::Expand(raw[b].y >> 16)};
        chain(0, left);
        chain(1, part);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            left[r][q] += part[r][q];
            part[r][q] = 0;
          }
        chain(2, right);
        chain(3, part);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
          for (int q = 0; q < 4; ++q)
            sum[r][q] = fmaf(left[r][q] + (right[r][q] + part[r][q]), scale[q], sum[r][q]);
      }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
#pragma unroll
      for (int q = 0; q < 4; ++q) total[r][q] = half ? total[r][q] + sum[r][q] : sum[r][q];
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r)
#pragma unroll
    for (int q = 0; q < 4; ++q) tile[wave][r * kColumnTile + lane * 4 + q] = total[r][q];
  __syncthreads();
  if (t >= Rows * kColumnTile) return;
  float v[kColumnWaves];
#pragma unroll
  for (int i = 0; i < kColumnWaves; ++i) v[i] = tile[i][t];
#pragma unroll
  for (int d = kColumnWaves / 2; d; d /= 2)
#pragma unroll
    for (int i = 0; i < d; ++i) v[i] += v[i + d];
  y[(t / kColumnTile) * a.n + blockIdx.x * kColumnTile + t % kColumnTile] = format::Expand(format::Bfloat(v[0]));
}

template <int Rows>
inline hipError_t ProjectColumns(Columns a, const float* x, float* y) {
  ColumnDecode<Rows><<<a.n / kColumnTile, 512>>>(a, x, y);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::g64
