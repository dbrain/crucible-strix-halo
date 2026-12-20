// The vision BF16 GEMM against an FP64 host product of the same BF16
// inputs, then timings at the tower's shapes.
#include "../../engine/model/nemochonk/kernels/vision_gemm.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "vision_test_util.h"

namespace {
using namespace crucible::nemochonk::kernels;

struct Shape {
  int m, n, k;
};

double Run(const Shape& s, bool check) {
  std::mt19937 rng(s.m + s.n * 7 + s.k * 13);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<uint16_t> a(size_t(s.m) * s.k), w(size_t(s.n) * s.k), c(size_t(s.m) * s.n);
  for (auto& x : a) x = BfBits(dist(rng));
  for (auto& x : w) x = BfBits(dist(rng) * 0.03f);
  Device<uint16_t> da(a.size()), dw(w.size()), dc(c.size());
  CHECK(hipMemcpy(da.p, a.data(), a.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dw.p, w.data(), w.size() * 2, hipMemcpyHostToDevice));
  CHECK(vision::Gemm(da.p, dw.p, dc.p, s.m, s.n, s.k, s.n, nullptr));
  CHECK(hipDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  constexpr int reps = 3;
  for (int r = 0; r < reps; ++r) CHECK(vision::Gemm(da.p, dw.p, dc.p, s.m, s.n, s.k, s.n, nullptr));
  CHECK(hipDeviceSynchronize());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
  std::printf("vision gemm m=%d n=%d k=%d %.3f ms %.2f TFLOP/s", s.m, s.n, s.k, ms, 2e-9 * s.m * s.n * s.k / ms);
  if (!check) {
    std::printf("\n");
    return 0;
  }
  CHECK(hipMemcpy(c.data(), dc.p, c.size() * 2, hipMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < s.m; r += r < 8 || r > s.m - 8 ? 1 : 37)
    for (int j = 0; j < s.n; ++j) {
      double ref = 0, mag = 0;
      for (int i = 0; i < s.k; ++i) {
        const double p = double(BfValue(a[size_t(r) * s.k + i])) * BfValue(w[size_t(j) * s.k + i]);
        ref += p;
        mag += std::fabs(p);
      }
      worst = std::fmax(worst, std::fabs(BfValue(c[size_t(r) * s.n + j]) - ref) / (std::fabs(ref) * 0x1p-8 + mag * 1e-6));
    }
  std::printf(" worst=%.3f (1 = one BF16 half-ulp plus 1e-6 of sum |a w|)\n", worst);
  return worst;
}
}  // namespace

int main() {
  bool ok = true;
  for (const Shape& s : {Shape{1, 256, 64}, Shape{130, 512, 128}, Shape{300, 256, 2048}, Shape{2552, 2048, 2048}})
    ok &= Run(s, true) <= 1.0;
  for (const Shape& s : {Shape{2552, 6144, 2048}, Shape{2552, 2048, 6144}, Shape{638, 2048, 8192}, Shape{638, 3072, 2048},
                         Shape{638, 3072, 3072}, Shape{12100, 2048, 2048}, Shape{12100, 6144, 2048}, Shape{12100, 2048, 6144}})
    Run(s, false);
  std::printf(ok ? "vision gemm parity passed\n" : "vision gemm parity FAILED\n");
  return ok ? 0 : 1;
}
