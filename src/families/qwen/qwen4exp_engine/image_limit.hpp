#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_LIMIT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_LIMIT_HPP_

#include <algorithm>
#include <cstdint>

namespace gufo::models::qwen4exp {

/// Most image tokens one conversation may hold (GUFO_QWEN4_IMAGE_TOKENS; 0
/// allows a context full of images). Sessions reserve memory for this many
/// embeddings, so prompts above it must be refused.
[[nodiscard]] constexpr std::uint32_t MaxImageTokens(
    std::uint32_t context) noexcept {
  constexpr std::uint32_t kLimit = GUFO_QWEN4_IMAGE_TOKENS;
  return kLimit == 0 ? context : std::min(kLimit, context);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_IMAGE_LIMIT_HPP_
