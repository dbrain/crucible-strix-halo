// Parity of the WMMA vision attention against the scalar FP32 online
// softmax kernel it replaced, on BF16 inputs at real vision geometry.
#include "../../engine/model/nemochonk/kernels/vision_attention.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "vision_test_util.h"

namespace {
using namespace crucible::nemochonk::kernels;

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
  return v;
}

__device__ __forceinline__ float RoundBf(float x) { return format::Expand(format::Bfloat(x)); }

__global__ void __launch_bounds__(256) ReferenceAttention(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    int n, int heads, int head_dim, float* __restrict__ out) {
  constexpr int kQTile = 8;
  constexpr int kKvTile = 16;
  constexpr int kMaxD = 128;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int t = int(blockIdx.x) * kQTile + warp;
  const int hidden = heads * head_dim;
  const float scale = rsqrtf(float(head_dim));

  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (t < n) {
    const float* q_ptr = q + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) q_reg[c] = q_ptr[d];
    }
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;

  __shared__ float s_k[kKvTile][kMaxD];
  __shared__ float s_v[kKvTile][kMaxD];

  for (int kv_base = 0; kv_base < n; kv_base += kKvTile) {
    const int tile_len = min(kKvTile, n - kv_base);
    // Cooperative load of tile_len * head_dim elements by 256 threads.
    for (int idx = tid; idx < tile_len * head_dim; idx += 256) {
      const int r = idx / head_dim;
      const int d = idx - r * head_dim;
      const size_t off = size_t(kv_base + r) * size_t(hidden) + size_t(h * head_dim + d);
      s_k[r][d] = k[off];
      s_v[r][d] = v[off];
    }
    __syncthreads();

    if (t < n) {
      for (int r = 0; r < tile_len; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (d < head_dim) dot = fmaf(q_reg[c], s_k[r][d], dot);
        }
        dot = WarpSum(dot) * scale;
        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (d < head_dim) o_reg[c] = o_reg[c] * alpha + p * s_v[r][d];
        }
        m_val = m_new;
      }
    }
    __syncthreads();
  }

  if (t < n) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* o_ptr = out + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) o_ptr[d] = RoundBf(o_reg[c] * inv_l);
    }
  }
}

template <int WAVES, int STEP = vision::kKeys / 16>
bool Case(int n, int heads, float spread, bool reference) {
  const int hidden = heads * vision::kVisionHeadDim;
  const size_t count = size_t(n) * hidden;
  std::mt19937 rng(n * 31 + heads);
  std::normal_distribution<float> dist(0.f, spread);
  std::vector<float> host[3];
  std::vector<uint16_t> bits[3];
  Device<float> q(count), k(count), v(count), want(count);
  Device<uint16_t> qb(count), kb(count), vb(count), vt(size_t(heads) * vision::kVisionHeadDim * vision::ValuePitch(n)), got(count);
  float* dev[3] = {q.p, k.p, v.p};
  uint16_t* devb[3] = {qb.p, kb.p, vb.p};
  for (int i = 0; i < 3; ++i) {
    host[i].resize(count);
    bits[i].resize(count);
    for (size_t j = 0; j < count; ++j) {
      bits[i][j] = BfBits(dist(rng));
      host[i][j] = BfValue(bits[i][j]);
    }
    CHECK(hipMemcpy(dev[i], host[i].data(), count * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(devb[i], bits[i].data(), count * 2, hipMemcpyHostToDevice));
  }
  CHECK(hipMemset(vt.p, 0xff, size_t(heads) * vision::kVisionHeadDim * vision::ValuePitch(n) * 2));
  auto timed = [&](auto launch) {
    CHECK(hipDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    launch();
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  CHECK(vision::TransposeValues(vb.p, n, heads, vt.p, nullptr));
  const double fast = timed([&] { CHECK((vision::Attention<WAVES, STEP>(qb.p, kb.p, vt.p, n, heads, got.p, nullptr))); });
  if (!reference) {
    std::printf("vision attention waves=%d step=%d n=%d heads=%d wmma=%.2f ms (timing only)\n", WAVES, STEP, n, heads, fast);
    return true;
  }
  const double slow = timed([&] {
    ReferenceAttention<<<dim3((n + 7) / 8, heads), 256>>>(q.p, k.p, v.p, n, heads, vision::kVisionHeadDim, want.p);
  });
  std::vector<uint16_t> a(count);
  std::vector<float> b(count);
  CHECK(hipMemcpy(a.data(), got.p, count * 2, hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(b.data(), want.p, count * 4, hipMemcpyDeviceToHost));
  double dot = 0, na = 0, nb = 0, worst = 0, peak = 0;
  for (size_t i = 0; i < count; ++i) {
    const double x = BfValue(a[i]);
    dot += x * b[i];
    na += x * x;
    nb += double(b[i]) * b[i];
    worst = std::fmax(worst, std::fabs(x - b[i]));
    peak = std::fmax(peak, std::fabs(double(b[i])));
  }
  const double cosine = dot / (std::sqrt(na * nb) + 1e-30), rel = worst / (peak + 1e-30);
  const bool ok = std::isfinite(cosine) && cosine > 0.99999 && rel < 1e-2;
  std::printf("vision attention waves=%d n=%d heads=%d spread=%.1f cos=%.8f rel_max=%.2e wmma=%.2f ms scalar=%.2f ms %s\n",
              WAVES, n, heads, spread, cosine, rel, fast, slow, ok ? "ok" : "FAIL");
  return ok;
}
}  // namespace

int main() {
  bool ok = true;
  for (int n : {1, 15, 24, 77, 130, 1024}) ok &= Case<8>(n, 2, 1.f, true);
  ok &= Case<8>(2552, 16, 1.f, true);
  ok &= Case<8>(2552, 16, 3.f, true);
  Case<8>(12100, 16, 1.f, false);
  std::printf(ok ? "vision attention parity passed\n" : "vision attention parity FAILED\n");
  return ok ? 0 : 1;
}
