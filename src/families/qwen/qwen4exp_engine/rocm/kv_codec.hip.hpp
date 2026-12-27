#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KV_CODEC_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KV_CODEC_HIP_HPP_

// Loads and stores of the K/V caches in either format (kv_format.hpp), for
// the kernel units that touch them.

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

#ifdef GUFO_QWEN4_KV_Q8
/// Eight neighbouring cached values: their codes and their block's scale.
struct KvRow8 {
  uint2 codes;
  __half scale;
};
/// `at` is a multiple of eight within a 256-wide head.
__device__ __forceinline__ KvRow8 LoadKv8(const KvElem* head,
                                          std::uint32_t at) {
  return {*reinterpret_cast<const uint2*>(head + at),
          *reinterpret_cast<const __half*>(head + kKvHeadDim + (at / 32) * 2)};
}
__device__ __forceinline__ KvRow8 ZeroKv8() {
  return {make_uint2(0u, 0u), __float2half(0.0f)};
}
__device__ __forceinline__ int KvCode(const KvRow8& r, std::uint32_t j) {
  const std::uint32_t word = j < 4 ? r.codes.x : r.codes.y;
  return static_cast<int>(word << (24 - 8 * (j % 4))) >> 24;
}
__device__ __forceinline__ void UnpackKv8(const KvRow8& r, float* out8) {
  const float scale = __half2float(r.scale);
#pragma unroll
  for (std::uint32_t j = 0; j < 8; ++j)
    out8[j] = static_cast<float>(KvCode(r, j)) * scale;
}
/// The eight values as F16, for the WMMA fragments.
__device__ __forceinline__ uint4 KvHalves8(const KvRow8& r) {
  const auto scale = __builtin_bit_cast(_Float16, r.scale);
  std::uint32_t words[4];
#pragma unroll
  for (std::uint32_t w = 0; w < 4; ++w) {
    const _Float16 lo =
        static_cast<_Float16>(static_cast<short>(KvCode(r, 2 * w))) * scale;
    const _Float16 hi =
        static_cast<_Float16>(static_cast<short>(KvCode(r, 2 * w + 1))) * scale;
    words[w] = static_cast<std::uint32_t>(__builtin_bit_cast(std::uint16_t, lo)) |
               static_cast<std::uint32_t>(__builtin_bit_cast(std::uint16_t, hi))
                   << 16;
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}
/// Stores value `i` of a head. All 32 lanes of a wave call this together with
/// the 32 values of one block. Codes use the scale as F16 rounds it.
__device__ __forceinline__ void StoreKvLane(KvElem* head, std::uint32_t i,
                                            float v) {
  const float x = Materialize(v);
  float amax = fabsf(x);
  amax = fmaxf(amax, XorLane(amax, 16));
  amax = fmaxf(amax, XorLane(amax, 8));
  amax = fmaxf(amax, XorLane(amax, 4));
  amax = fmaxf(amax, XorLane(amax, 2));
  amax = fmaxf(amax, XorLane(amax, 1));
  const __half stored = __float2half(amax / 127.0f);
  const float scale = __half2float(stored);
  const float code =
      scale == 0.0f ? 0.0f : fminf(fmaxf(roundf(x / scale), -127.0f), 127.0f);
  head[i] = static_cast<KvElem>(static_cast<int>(code));
  if (i % 32 == 0)
    *reinterpret_cast<__half*>(head + kKvHeadDim + i / 16) = stored;
}
#else
using KvRow8 = uint4;
__device__ __forceinline__ KvRow8 LoadKv8(const KvElem* head,
                                          std::uint32_t at) {
  return *reinterpret_cast<const uint4*>(head + at);
}
__device__ __forceinline__ KvRow8 ZeroKv8() {
  return make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ void UnpackKv8(const KvRow8& packed, float* out8) {
  const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const float2 f = __half22float2(h2[j]);
    out8[2 * j] = f.x;
    out8[2 * j + 1] = f.y;
  }
}
__device__ __forceinline__ uint4 KvHalves8(const KvRow8& r) {
  return r;
}
__device__ __forceinline__ void StoreKvLane(KvElem* head, std::uint32_t i,
                                            float v) {
  head[i] = __float2half(v);
}
#endif

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KV_CODEC_HIP_HPP_
