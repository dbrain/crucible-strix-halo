// Host helpers shared by the vision kernel parity tests.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(x) do { if ((x) != hipSuccess) { std::fprintf(stderr, "HIP error %s\n", #x); std::exit(2); } } while (0)

inline float Bf(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
  std::memcpy(&x, &u, 4);
  return x;
}

inline uint16_t BfBits(float x) {
  x = Bf(x);
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t(u >> 16);
}

inline float BfValue(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

template <class T> struct Device {
  T* p = nullptr;
  explicit Device(size_t n) { CHECK(hipMalloc(&p, n * sizeof(T))); }
  ~Device() { (void)hipFree(p); }
};
