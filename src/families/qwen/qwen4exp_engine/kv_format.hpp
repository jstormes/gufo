#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_FORMAT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_FORMAT_HPP_

#include <cstddef>

namespace gufo::models::qwen4exp {

/// How the K/V caches are stored (GUFO_QWEN4_KV_Q8). F16 is the default. The
/// 8-bit form has GGUF Q8_0's precision: blocks of 32 codes in [-127, 127]
/// with one F16 scale. A 256-wide head keeps its codes together, for aligned
/// loads: 256 codes, then the eight blocks' scales (272 bytes, against 512).
#ifdef GUFO_QWEN4_KV_Q8
inline constexpr bool kKvQ8 = true;
#else
inline constexpr bool kKvQ8 = false;
#endif
inline constexpr std::size_t kKvHeadDim = 256;

/// Bytes of `values` cached values (whole heads with kKvQ8).
constexpr std::size_t KvBytes(std::size_t values) noexcept {
  return kKvQ8 ? values / 32 * 34 : values * 2;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_FORMAT_HPP_
