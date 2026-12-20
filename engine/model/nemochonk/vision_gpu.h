// Wave32 HIP vision encoder, aliased GPU workspace, and embedding override scatter for NemoChonk Nano
// (Mistral 5 Nano Pixtral vision tower). Activations between kernels are BF16; the residual stream is
// FP32 holding BF16 values. Every projection runs through kernels::vision::Gemm.
#pragma once

#include "vision.h"
#include "weights.h"
#include "kernels/vision_gemm.h"
#include "kernels/vision_attention.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk::gpu {

namespace vision_detail {
using kernels::format::Bfloat;
using kernels::format::Expand;

inline constexpr int kPatchDim = 3 * kVisionPatch * kVisionPatch, kPatchK = (kPatchDim + 63) / 64 * 64;

// Normalized BF16 patches [n][kPatchK] in (channel, dy, dx) order, zero past kPatchDim.
// Grid: n, Block: 256.
__global__ void __launch_bounds__(256) VisionPatchifyKernel(const uint8_t* __restrict__ rgb_hwc, int pw,
                                                            uint16_t* __restrict__ out) {
  const int tok = int(blockIdx.x), gh = tok / pw, gw = tok - gh * pw, w_px = pw * kVisionPatch;
  for (int i = int(threadIdx.x); i < kPatchK; i += 256) {
    uint16_t value = 0;
    if (i < kPatchDim) {
      const int ch = i / (kVisionPatch * kVisionPatch), rem = i % (kVisionPatch * kVisionPatch);
      const int y = gh * kVisionPatch + rem / kVisionPatch, x = gw * kVisionPatch + rem % kVisionPatch;
      const float px = float(rgb_hwc[(size_t(y) * w_px + x) * 3 + ch]);
      const float mean = ch == 0 ? kVisionMean[0] : ch == 1 ? kVisionMean[1] : kVisionMean[2];
      const float inv_std = ch == 0 ? 1.0f / kVisionStd[0] : ch == 1 ? 1.0f / kVisionStd[1] : 1.0f / kVisionStd[2];
      value = Bfloat((px / 255.0f - mean) * inv_std);
    }
    out[size_t(tok) * kPatchK + i] = value;
  }
}

// patch_conv [hidden][kPatchDim] -> [hidden][kPatchK], zero padded.
__global__ void __launch_bounds__(256) VisionPadPatchWeightKernel(const uint16_t* __restrict__ w, int hidden,
                                                                  uint16_t* __restrict__ out) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= size_t(hidden) * kPatchK) return;
  const int row = int(i / kPatchK), c = int(i % kPatchK);
  out[i] = c < kPatchDim ? w[size_t(row) * kPatchDim + c] : uint16_t(0);
}

__global__ void __launch_bounds__(256) VisionExpandKernel(const uint16_t* __restrict__ src, float* __restrict__ dst,
                                                          size_t n) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = Expand(src[i]);
}

// x += delta (BF16-rounded sum) when delta is set, then RMSNorm (eps = 1e-5) of the FP32 row into BF16.
// Grid: rows, Block: 256.
__global__ void __launch_bounds__(256) VisionRmsNormKernel(float* __restrict__ x, const uint16_t* __restrict__ delta,
                                                           const uint16_t* __restrict__ w, int dim,
                                                           uint16_t* __restrict__ out) {
  float* src = x + size_t(blockIdx.x) * dim;
  uint16_t* dst = out + size_t(blockIdx.x) * dim;
  __shared__ float partial[8];
  float ss = 0.0f;
  for (int i = int(threadIdx.x); i < dim; i += 256) {
    if (delta) src[i] = Expand(Bfloat(src[i] + Expand(delta[size_t(blockIdx.x) * dim + i])));
    ss = fmaf(src[i], src[i], ss);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor(ss, d, 32);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = ss;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) total += partial[i];
  const float inv = rsqrtf(total / float(dim) + kVisionNormEps);
  for (int i = int(threadIdx.x); i < dim; i += 256) dst[i] = Bfloat(src[i] * inv * Expand(w[i]));
}

// Pixtral 2D interleaved RoPE on BF16 Q and K in place. Grid: n, Block: 256.
__global__ void __launch_bounds__(256) Vision2DRopeKernel(uint16_t* __restrict__ q, uint16_t* __restrict__ k, int pw,
                                                          int hidden, int head_dim) {
  const int tok = int(blockIdx.x), half = head_dim >> 1, quarter = head_dim >> 2, gh = tok / pw, gw = tok - gh * pw;
  for (int i = int(threadIdx.x); i < hidden / 2; i += 256) {
    const int pair = i % half;
    const bool is_w = pair >= quarter;
    const int j = is_w ? (pair - quarter) : pair;
    const float exp_arg = -float(is_w ? (4 * j + 2) : (4 * j)) / float(head_dim);
    const float angle = float(is_w ? gw : gh) * powf(kVisionRopeTheta, exp_arg);
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    const size_t base = size_t(tok) * hidden + 2 * i;
    const uint32_t qp = *reinterpret_cast<const uint32_t*>(q + base), kp = *reinterpret_cast<const uint32_t*>(k + base);
    const float q0 = Expand(uint16_t(qp)), q1 = Expand(uint16_t(qp >> 16));
    const float k0 = Expand(uint16_t(kp)), k1 = Expand(uint16_t(kp >> 16));
    *reinterpret_cast<uint32_t*>(q + base) = uint32_t(Bfloat(q0 * cs - q1 * sn)) | uint32_t(Bfloat(q0 * sn + q1 * cs)) << 16;
    *reinterpret_cast<uint32_t*>(k + base) = uint32_t(Bfloat(k0 * cs - k1 * sn)) | uint32_t(Bfloat(k0 * sn + k1 * cs)) << 16;
  }
}

__global__ void __launch_bounds__(256) VisionSwiGluKernel(uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                                          size_t n) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) {
    const float g = Expand(gate[i]);
    gate[i] = Bfloat(g / (1.0f + expf(-g)) * Expand(up[i]));
  }
}

// 2x2 channel-major F.unfold order: dst[mr*gw + mc, d*4 + sr*2 + sc] = src[(2*mr+sr)*pw + (2*mc+sc), d].
// Grid: (n_merged, ceil(hidden / 256)), Block: 256.
__global__ void __launch_bounds__(256) VisionUnfoldMergeKernel(const uint16_t* __restrict__ src, int pw, int gw,
                                                               int hidden, uint16_t* __restrict__ dst) {
  const int m = int(blockIdx.x), d = int(blockIdx.y) * 256 + int(threadIdx.x);
  if (d >= hidden) return;
  const int mr = m / gw, mc = m - mr * gw;
  uint16_t* out = dst + size_t(m) * size_t(hidden * 4) + size_t(d * 4);
#pragma unroll
  for (int s = 0; s < 4; ++s) out[s] = src[size_t((2 * mr + s / 2) * pw + (2 * mc + s % 2)) * hidden + d];
}

__global__ void __launch_bounds__(256) VisionGeluTanhKernel(uint16_t* __restrict__ x, size_t n) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float v = Expand(x[i]);
    x[i] = Bfloat(0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v))));
  }
}

inline dim3 Elementwise(size_t n) { return dim3(unsigned((n + 255) / 256)); }

// Scatter projected image embeddings [n_overrides, kWidth] into target streams (streams=3) or Teach temp (streams=1).
// Grid: (kWidth / 256, n_overrides), Block: 256. SCRATCH=0.
template <class Storage>
__global__ void __launch_bounds__(256) ScatterEmbedOverridesKernel(
    Storage* __restrict__ dst, const int* __restrict__ local_rows, const float* __restrict__ embeds,
    int streams, int row_shift, int max_rows) {
  const int idx = int(blockIdx.y);
  const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
  const int row = local_rows[idx] - row_shift;
  if (row < 0 || row >= max_rows) return;
  const float val_f = RoundBf(embeds[size_t(idx) * size_t(kWidth) + size_t(col)]);
  Storage val;
  if constexpr (std::is_same_v<Storage, uint16_t>) {
    val = kernels::format::Bfloat(val_f);
  } else {
    val = val_f;
  }
  for (int s = 0; s < streams; ++s) {
    dst[(size_t(row) * size_t(streams) + size_t(s)) * size_t(kWidth) + size_t(col)] = val;
  }
}

}  // namespace vision_detail

// Dedicated aliased GPU scratch arena allocated only when --vision 1 is active; fits kVisionWorkspaceBytes.
struct VisionGpuWorkspace {
  Buffer arena;
  float* x = nullptr;            // [12100, 2048] FP32 residual
  uint16_t* h = nullptr;         // [12100, 2048] normed rows, attention output
  float* out = nullptr;          // [3025, 3072] (also override upload staging up to kChunk rows)
  uint8_t* rgb_u8 = nullptr;     // [1540 * 1540 * 3]
  int* override_rows = nullptr;  // [kChunk]

  // Aliased phases.
  uint16_t* patches = nullptr;   // embed: [12100, 640]
  uint16_t* patch_w = nullptr;   //        [2048, 640]
  uint16_t* q = nullptr;         // attention: [12100, 2048] each, vt [16, 128, 12160]
  uint16_t* k = nullptr;
  uint16_t* v = nullptr;
  uint16_t* vt = nullptr;
  uint16_t* gate = nullptr;      // MLP: [12100, 6144] each
  uint16_t* up = nullptr;
  uint16_t* unfold = nullptr;    // merger: [3025, 8192], [3025, 2048], [3025, 3072]
  uint16_t* merged = nullptr;
  uint16_t* adapter_mid = nullptr;

  void Init() {
    if (arena.Data()) return;
    arena.Allocate(kVisionWorkspaceBytes);
    size_t off = 0;
    auto take = [&](size_t& cur, size_t bytes) -> uint8_t* {
      const size_t aligned = Aligned(bytes);
      Require(cur + aligned <= kVisionWorkspaceBytes, "vision GPU workspace overflow");
      uint8_t* p = arena.Data() + cur;
      cur += aligned;
      return p;
    };
    auto bf = [&](size_t& cur, size_t count) { return reinterpret_cast<uint16_t*>(take(cur, count * 2)); };
    const size_t nh = size_t(kVisionMaxPatches) * kVisionHidden;
    x = reinterpret_cast<float*>(take(off, nh * sizeof(float)));
    h = bf(off, nh);
    const size_t out_floats = std::max(size_t(kVisionMaxMergedTokens), size_t(kChunk)) * size_t(kWidth);
    out = reinterpret_cast<float*>(take(off, out_floats * sizeof(float)));
    rgb_u8 = take(off, size_t(kVisionMaxImageSize) * kVisionMaxImageSize * 3u);
    override_rows = reinterpret_cast<int*>(take(off, size_t(kChunk) * sizeof(int)));
    size_t cur = off;
    patches = bf(cur, size_t(kVisionMaxPatches) * vision_detail::kPatchK);
    patch_w = bf(cur, size_t(kVisionHidden) * vision_detail::kPatchK);
    cur = off;
    q = bf(cur, nh);
    k = bf(cur, nh);
    v = bf(cur, nh);
    vt = bf(cur, size_t(kVisionHeads) * kernels::vision::kVisionHeadDim * kernels::vision::ValuePitch(kVisionMaxPatches));
    cur = off;
    gate = bf(cur, size_t(kVisionMaxPatches) * kVisionInner);
    up = bf(cur, size_t(kVisionMaxPatches) * kVisionInner);
    cur = off;
    unfold = bf(cur, size_t(kVisionMaxMergedTokens) * kVisionHidden * 4);
    merged = bf(cur, size_t(kVisionMaxMergedTokens) * kVisionHidden);
    adapter_mid = bf(cur, size_t(kVisionMaxMergedTokens) * kWidth);
  }
};

// Full GPU forward for one NemoChonk Pixtral image.
// Returns host vector of [(height/28)*(width/28) * text_dim] BF16-rounded FP32 embeddings.
inline std::vector<float> GpuEncodeVisionImage(
    const VisionWeightsPlan& w, VisionGpuWorkspace& ws, const uint8_t* rgb_hwc, int height, int width,
    int num_layers = kVisionLayers, int hidden = kVisionHidden, int heads = kVisionHeads,
    int inner = kVisionInner, int text_dim = kWidth) {
  namespace d = vision_detail;
  namespace kv = kernels::vision;
  Require(w.loaded && ws.arena.Data() != nullptr, "vision GPU weights or workspace not initialized");
  Require(height >= kVisionUnit && height <= kVisionMaxImageSize && (height % kVisionUnit) == 0 &&
          width >= kVisionUnit && width <= kVisionMaxImageSize && (width % kVisionUnit) == 0,
          "invalid vision image dimensions");
  Require(hidden == heads * kv::kVisionHeadDim && hidden <= kVisionHidden && inner <= kVisionInner && text_dim <= kWidth,
          "unsupported vision geometry");

  const int ph = height / kVisionPatch, pw = width / kVisionPatch, n = ph * pw;
  const int gw = pw / kVisionMerge, n_merged = (ph / kVisionMerge) * gw;
  const size_t x_elems = size_t(n) * hidden;

  Buffer::Upload(ws.rgb_u8, rgb_hwc, size_t(height) * width * 3u);
  d::VisionPatchifyKernel<<<n, 256>>>(ws.rgb_u8, pw, ws.patches);
  d::VisionPadPatchWeightKernel<<<d::Elementwise(size_t(hidden) * d::kPatchK), 256>>>(w.patch_conv, hidden, ws.patch_w);
  HIP_OK(hipGetLastError());
  HIP_OK(kv::Gemm(ws.patches, ws.patch_w, ws.h, n, hidden, d::kPatchK, hidden, nullptr));
  d::VisionExpandKernel<<<d::Elementwise(x_elems), 256>>>(ws.h, ws.x, x_elems);
  d::VisionRmsNormKernel<<<n, 256>>>(ws.x, nullptr, w.ln_pre, hidden, ws.h);
  d::VisionExpandKernel<<<d::Elementwise(x_elems), 256>>>(ws.h, ws.x, x_elems);
  HIP_OK(hipGetLastError());

  const size_t inner_elems = size_t(n) * inner;
  const uint16_t* pending = nullptr;
  for (int l = 0; l < num_layers; ++l) {
    const auto& lw = w.layers[l];
    d::VisionRmsNormKernel<<<n, 256>>>(ws.x, pending, lw.attention_norm, hidden, ws.h);
    HIP_OK(hipGetLastError());
    HIP_OK(kv::Gemm(ws.h, lw.wq, ws.q, n, hidden, hidden, hidden, nullptr));
    HIP_OK(kv::Gemm(ws.h, lw.wk, ws.k, n, hidden, hidden, hidden, nullptr));
    HIP_OK(kv::Gemm(ws.h, lw.wv, ws.v, n, hidden, hidden, hidden, nullptr));
    d::Vision2DRopeKernel<<<n, 256>>>(ws.q, ws.k, pw, hidden, kv::kVisionHeadDim);
    HIP_OK(hipGetLastError());
    HIP_OK(kv::TransposeValues(ws.v, n, heads, ws.vt, nullptr));
    HIP_OK(kv::Attention(ws.q, ws.k, ws.vt, n, heads, ws.h, nullptr));
    HIP_OK(kv::Gemm(ws.h, lw.wo, ws.q, n, hidden, hidden, hidden, nullptr));
    d::VisionRmsNormKernel<<<n, 256>>>(ws.x, ws.q, lw.ffn_norm, hidden, ws.h);
    HIP_OK(hipGetLastError());
    HIP_OK(kv::Gemm(ws.h, lw.w1, ws.gate, n, inner, hidden, inner, nullptr));
    HIP_OK(kv::Gemm(ws.h, lw.w3, ws.up, n, inner, hidden, inner, nullptr));
    d::VisionSwiGluKernel<<<d::Elementwise(inner_elems), 256>>>(ws.gate, ws.up, inner_elems);
    HIP_OK(hipGetLastError());
    HIP_OK(kv::Gemm(ws.gate, lw.w2, ws.up, n, hidden, inner, hidden, nullptr));
    HIP_OK(hipGetLastError());
    pending = ws.up;
  }

  d::VisionRmsNormKernel<<<n, 256>>>(ws.x, pending, w.pre_mm_projector_norm, hidden, ws.h);
  d::VisionUnfoldMergeKernel<<<dim3(n_merged, (hidden + 255) / 256), 256>>>(ws.h, pw, gw, hidden, ws.unfold);
  HIP_OK(hipGetLastError());
  HIP_OK(kv::Gemm(ws.unfold, w.patch_merger, ws.merged, n_merged, hidden, hidden * 4, hidden, nullptr));
  HIP_OK(kv::Gemm(ws.merged, w.adapter_w_in, ws.adapter_mid, n_merged, text_dim, hidden, text_dim, nullptr));
  const size_t out_elems = size_t(n_merged) * text_dim;
  d::VisionGeluTanhKernel<<<d::Elementwise(out_elems), 256>>>(ws.adapter_mid, out_elems);
  HIP_OK(hipGetLastError());
  HIP_OK(kv::Gemm(ws.adapter_mid, w.adapter_w_out, ws.unfold, n_merged, text_dim, text_dim, text_dim, nullptr));
  d::VisionExpandKernel<<<d::Elementwise(out_elems), 256>>>(ws.unfold, ws.out, out_elems);
  HIP_OK(hipGetLastError());

  std::vector<float> host_out(out_elems);
  Buffer::Fetch(host_out.data(), ws.out, out_elems * sizeof(float));
  return host_out;
}

template <class Storage>
inline void ScatterEmbedOverrides(Storage* dst, VisionGpuWorkspace& ws,
                                  std::span<const int> local_rows, std::span<const float> flat_embeds,
                                  int streams, int row_shift, int max_rows) {
  if (local_rows.empty()) return;
  const int count = int(local_rows.size());
  Require(count <= kChunk && flat_embeds.size() == size_t(count) * size_t(kWidth) && max_rows > 0,
          "invalid embed override span");
  Buffer::Upload(ws.override_rows, local_rows.data(), local_rows.size_bytes());
  Buffer::Upload(ws.out, flat_embeds.data(), flat_embeds.size_bytes());
  vision_detail::ScatterEmbedOverridesKernel<<<dim3(kWidth / 256, count), 256>>>(
      dst, ws.override_rows, ws.out, streams, row_shift, max_rows);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::nemochonk::gpu
