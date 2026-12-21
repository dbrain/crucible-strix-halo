// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "batch_decode.h"
#include "panel.h"
#include <algorithm>

namespace crucible::nemochonk::kernels {
namespace linear {
// Routed W2 codes by column: 768 nibbles in 384 bytes per input. The input is a
// squared ReLU and mostly zero, so decode reads only the columns it needs.
// Scales keep the row-major expert_scales.h format.
constexpr int kColumnBytes = 768/2, kColumnRowsPerTile = 128, kColumnBlocks = 768/kColumnRowsPerTile;

template<class = void>
__global__ void TransposeW2(uint8_t* const* planes, uint8_t* work, int first) {
  // One block owns 32 columns. Thread t writes rows 8*(t%96)..+7 of each.
  const int id=first+blockIdx.y, base=blockIdx.x*32, group=threadIdx.x;
  if (group>=96) return;
  const auto* src=planes[(id/kExperts*4+2)*kExperts+id%kExperts];
  auto* dst=reinterpret_cast<uint32_t*>(work+size_t(blockIdx.y)*4096*kColumnBytes);
  unsigned out[32]={};
#pragma unroll 1
  for (int r=0;r<8;++r) {
    U32x4 row;
    __builtin_memcpy(&row,src+(group*8+r)*2048+base/2,sizeof(row));
#pragma unroll
    for (int c=0;c<32;++c) out[c]|=((row[c/8]>>(c%8*4))&15)<<(4*r);
  }
#pragma unroll
  for (int c=0;c<32;++c) dst[(base+c)*96+group]=out[c];
}

template<class = void>
__global__ void StoreW2(uint8_t* const* planes, const uint8_t* work, int first) {
  const int id=first+blockIdx.y;
  auto* dst=reinterpret_cast<U32x4*>(planes[(id/kExperts*4+2)*kExperts+id%kExperts]);
  const auto* src=reinterpret_cast<const U32x4*>(work+size_t(blockIdx.y)*4096*kColumnBytes);
  const int i=blockIdx.x*256+threadIdx.x;
  dst[i]=src[i];
}

struct ColumnStage {
  float sum[kWaves][4][kColumnRowsPerTile];
};

// Each wave owns a quarter of the inputs and all 128 outputs of the block.
// The sum order depends only on the output row, so AR and verify rows agree.
template<int Count>
__device__ __forceinline__ void ColumnGroup(ExpertTable table, int id, const int* slots, const float* x, float* y,
                                            ColumnStage& stage) {
  constexpr int K=4096, N=768, span=K/kWaves;
  const int t=threadIdx.x, lane=t&31, wave=__builtin_amdgcn_readfirstlane(t>>5);
  const int row=blockIdx.x*kColumnRowsPerTile+lane*4;
  const auto weights=StreamRsrc(reinterpret_cast<const uint32_t*>(table[2*kExperts+id]),N*K/2);
  const auto* codes=reinterpret_cast<const uint32_t*>(table[3*kExperts+id]);
  uint32_t words[4][2];
#pragma unroll
  for (int q=0;q<4;++q) __builtin_memcpy(words[q],codes+(row+q)*8+wave*2,sizeof(words[q]));
  const float* src[Count];
#pragma unroll
  for (int r=0;r<Count;++r) src[r]=x+slots[r]*K+wave*span+lane;
  struct Input { float v[Count]; };
  auto load=[&](int g) {
    Input in;
#pragma unroll
    for (int r=0;r<Count;++r) in.v[r]=src[r][g*32];
    return in;
  };
  float sum[Count][4]={};
  Input next=load(0);
#pragma unroll 1
  for (int g=0;g<span/32;++g) {
    const Input in=next;
    if (g+1<span/32) next=load(g+1);
    unsigned need=0;
#pragma unroll
    for (int r=0;r<Count;++r) need|=unsigned(__ballot(in.v[r]!=0.f));
    if (!need) continue;
    // Neighboring blocks share each 128-byte line, so keep it in L2.
    unsigned code[32];
#pragma unroll
    for (int i=0;i<32;++i) {
      code[i]=0;
      if ((need>>i)&1) code[i]=uint16_t(__builtin_amdgcn_raw_buffer_load_b16(weights,
          row/2,(wave*span+g*32+i)*kColumnBytes,kCacheDefault));
    }
    float part[Count][4]={};
#pragma unroll
    for (int i=0;i<32;++i) {
      if (!((need>>i)&1)) continue;
      // Keeps the unpack in this branch; hoisted, it overflows the registers.
      unsigned p=code[i];
      asm volatile("" : "+v"(p));
      p=(p&0x0f0fu)|((p&0xf0f0u)<<12);
      const unsigned m=__builtin_amdgcn_perm(0x46444240u,0x3e3c3800u,p&0x07070707u)|((p<<4)&0x80808080u);
      const unsigned half[2]={(m&0x00ff00ffu)<<8,m&0xff00ff00u};
      const auto w=__builtin_bit_cast(_Float16 __attribute__((ext_vector_type(4))),half);
#pragma unroll
      for (int r=0;r<Count;++r) {
        const float v=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(in.v[r]),i));
#pragma unroll
        for (int q=0;q<4;++q) part[r][q]=fmaf(float(w[q]),v,part[r][q]);
      }
    }
#pragma unroll
    for (int q=0;q<4;++q) {
      const float scale=format::Scale(expert_scales::FromWord<true>(codes,words[q][g/16],g%16));
#pragma unroll
      for (int r=0;r<Count;++r) sum[r][q]=fmaf(part[r][q],scale,sum[r][q]);
    }
  }
#pragma unroll
  for (int r=0;r<Count;++r)
#pragma unroll
    for (int q=0;q<4;++q) stage.sum[wave][r][lane*4+q]=sum[r][q];
  __syncthreads();
#pragma unroll
  for (int r=0;r<Count;++r)
    y[slots[r]*N+blockIdx.x*kColumnRowsPerTile+t]=(stage.sum[0][r][t]+stage.sum[1][r][t])+
                                                  (stage.sum[2][r][t]+stage.sum[3][r][t]);
  __syncthreads();
}

__device__ __forceinline__ void ColumnTile(ExpertTable table, Tile tile, const int* perm, const float* x, float* y,
                                           ColumnStage& stage) {
  const int* slots=perm+tile.first;
  if (tile.expert==kExperts) {
#pragma unroll 1
    for (int i=0;i<tile.span;++i) y[slots[i]*768+blockIdx.x*kColumnRowsPerTile+threadIdx.x]=0;
    return;
  }
#pragma unroll 1
  for (int i=0;i<tile.span;i+=4) {
    const int count=min(4,tile.span-i);
    if (count==1) ColumnGroup<1>(table,tile.expert,slots+i,x,y,stage);
    else if (count==2) ColumnGroup<2>(table,tile.expert,slots+i,x,y,stage);
    else if (count==3) ColumnGroup<3>(table,tile.expert,slots+i,x,y,stage);
    else ColumnGroup<4>(table,tile.expert,slots+i,x,y,stage);
  }
}

// The queues of GroupRoutes<true>: groups of up to four routes from the front, wider ones from the back.
__device__ __forceinline__ void ColumnQueue(ExpertTable table, const Tile* tiles, const int* perm, const float* x,
                                            float* y, int slots, int group, int groups, ColumnStage& stage) {
#pragma unroll 1
  for (int i=group;i<slots;i+=groups) {
    const Tile tile=tiles[i];
    if (!tile.span || tile.span>4) break;
    ColumnTile(table,tile,perm,x,y,stage);
  }
#pragma unroll 1
  for (int i=slots-1-group;i>=0;i-=groups) {
    const Tile tile=tiles[i];
    if (tile.span<=4) break;
    ColumnTile(table,tile,perm,x,y,stage);
  }
}

template<class = void>
__global__ void __launch_bounds__(kNemoThreads) ColumnQueueKernel(
    ExpertTable table, const Tile* tiles, const int* perm, const float* x, float* y, int slots) {
  __shared__ ColumnStage stage;
  ColumnQueue(table,tiles,perm,x,y,slots,blockIdx.y,gridDim.y,stage);
}

__device__ __forceinline__ void ColumnSlot(ExpertTable table, const int* ids, int slot, const float* x, float* y,
                                           ColumnStage& stage) {
  const int id=ids[slot];
  if (unsigned(id)>=kExperts) y[slot*768+blockIdx.x*kColumnRowsPerTile+threadIdx.x]=0;
  else ColumnGroup<1>(table,id,&slot,x,y,stage);
}

template<class = void>
__global__ void __launch_bounds__(kNemoThreads) ColumnSlotKernel(
    ExpertTable table, const int* ids, const float* x, float* y) {
  __shared__ ColumnStage stage;
  ColumnSlot(table,ids,blockIdx.y,x,y,stage);
}

// The StripedWeights interface over the column codes. Each thread loads 8
// outputs of 4 inputs, and WMMA sees the same values.
struct ColumnWeights {
  const uint8_t* weight;
  const uint32_t* codes;
  int row, out, in;
  uint32_t raw[4], words[8];
  struct Values { uint2 row[8]; };
  __device__ __forceinline__ ColumnWeights(const uint8_t* w,const uint8_t* s,int first) :
      weight(w+threadIdx.x%16*4*kColumnBytes+(first+threadIdx.x/16*8)/2), codes(reinterpret_cast<const uint32_t*>(s)),
      row(first+threadIdx.x/16*8), out(threadIdx.x/16*8), in(threadIdx.x%16*4) {}
  __device__ __forceinline__ void Read(int j) {
#pragma unroll
    for (int c=0;c<4;++c) __builtin_memcpy(&raw[c],weight+(j+c)*kColumnBytes,sizeof(uint32_t));
    if (j%512==0)
#pragma unroll
      for (int r=0;r<8;++r) words[r]=codes[(row+r)*8+j/512];
  }
  __device__ __forceinline__ Values Table(int j) const {
    NemoHalf8 w[4];
#pragma unroll
    for (int c=0;c<4;++c) w[c]=Unpack(raw[c]);
    Values out;
#pragma unroll
    for (int r=0;r<8;++r) {
      const float scale=format::Scale(expert_scales::FromWord<true>(codes,words[r],(j+in)/32));
      unsigned v[4];
#pragma unroll
      for (int c=0;c<4;++c) v[c]=__float_as_uint(float(w[c][r])*scale);
      out.row[r]=make_uint2(__builtin_amdgcn_perm(v[1],v[0],0x07060302u),__builtin_amdgcn_perm(v[3],v[2],0x07060302u));
    }
    return out;
  }
  __device__ __forceinline__ void Store(W2Stage& stage,const Values& values) const {
    const int p=in/8;
#pragma unroll
    for (int r=0;r<8;++r) reinterpret_cast<uint2*>(&stage.b[p][(out+r)^p])[in/4%2]=values.row[r];
  }
};
}  // namespace linear

// Convert the row-major W2 planes of every expert in place, one group of matrices at a time.
inline hipError_t ColumnW2(uint8_t* const* planes, int experts, uint8_t* work, int batch) {
  constexpr int bytes=4096*linear::kColumnBytes;
  for (int first=0;first<experts;first+=batch) {
    const int count=std::min(batch,experts-first);
    linear::TransposeW2<><<<dim3(4096/32,count),128>>>(planes,work,first);
    linear::StoreW2<><<<dim3(bytes/16/256,count),256>>>(planes,work,first);
  }
  return hipGetLastError();
}

// W2 for any number of decode rows: slots of one expert share its weight loads.
inline hipError_t ExpertColumns(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                const float* x, float* y) {
  linear::ColumnQueueKernel<><<<dim3(linear::kColumnBlocks,slots<=40 ? slots : (slots+3)/4),linear::kNemoThreads>>>(table,tiles,perm,x,y,slots);
  return hipGetLastError();
}
inline hipError_t ExpertColumns(ExpertTable table, const int* ids, int slots, const float* x, float* y) {
  linear::ColumnSlotKernel<><<<dim3(linear::kColumnBlocks,slots),linear::kNemoThreads>>>(table,ids,x,y);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
