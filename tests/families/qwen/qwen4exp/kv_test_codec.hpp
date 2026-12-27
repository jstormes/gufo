#ifndef GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_KV_TEST_CODEC_HPP_
#define GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_KV_TEST_CODEC_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::test {

using gufo::models::qwen4exp::kKvHeadDim;
using gufo::models::qwen4exp::kKvQ8;
using gufo::models::qwen4exp::rocm::KvElem;
using gufo::models::qwen4exp::rocm::KvElems;

/// A power-of-two scale: code * scale is exact in F16 and in float, so the
/// kernels and the FP64 reference start from the same values.
inline float TestKvScale(const __half* block) {
  float amax = 0.0F;
  for (std::size_t i = 0; i < 32; ++i)
    amax = std::max(amax, std::fabs(__half2float(block[i])));
  if (amax == 0.0F)
    return 0.0F;
  // The smallest power of two reaching amax with 127 codes: a rounded block
  // whose largest code is 127 keeps its scale.
  int exponent = 0;
  const float mantissa = std::frexp(amax / 127.0F, &exponent);
  return std::ldexp(1.0F, mantissa == 0.5F ? exponent - 1 : exponent);
}
/// Rounds values to what the 8-bit cache holds; nothing for an F16 cache.
inline void RoundToKv(std::vector<__half>& values) {
  if (!kKvQ8)
    return;
  for (std::size_t b = 0; b + 32 <= values.size(); b += 32) {
    const float scale = TestKvScale(&values[b]);
    for (std::size_t i = b; scale != 0.0F && i < b + 32; ++i)
      values[i] = __float2half(
          std::round(__half2float(values[i]) / scale) * scale);
  }
}
/// The cache holding `values` (whole heads, rounded by RoundToKv).
inline std::vector<KvElem> EncodeKv(const std::vector<__half>& values) {
  std::vector<KvElem> out(KvElems(values.size()));
#ifdef GUFO_QWEN4_KV_Q8
  for (std::size_t i = 0; i < values.size(); i += 32) {
    const float scale = TestKvScale(&values[i]);
    KvElem* head = out.data() + KvElems(i / kKvHeadDim * kKvHeadDim);
    const std::size_t at = i % kKvHeadDim;
    for (std::size_t j = 0; j < 32; ++j)
      head[at + j] = static_cast<KvElem>(static_cast<int>(
          scale == 0.0F ? 0.0F
                        : std::round(__half2float(values[i + j]) / scale)));
    const __half stored = __float2half(scale);
    std::memcpy(head + kKvHeadDim + at / 16, &stored, sizeof(stored));
  }
#else
  std::copy(values.begin(), values.end(), out.begin());
#endif
  return out;
}

}  // namespace gufo::test

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_KV_TEST_CODEC_HPP_
