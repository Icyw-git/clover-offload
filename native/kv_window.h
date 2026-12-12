#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

struct llama_context;

namespace clover {

// Experimental cap for K and V combined at the first full-attention layer.
inline constexpr std::size_t kv_window_bytes = 32 * 1024;

template<class Cells>
constexpr std::size_t prefix_rows(const Cells &cells, int prefix, std::size_t pair_bytes) {
    if (cells.seq_pos_max(0) != prefix - 1 || cells.get_used() != static_cast<uint32_t>(prefix))
        throw std::logic_error("attention KV does not match committed prefix");
    if (prefix == 0) return 0;
    const std::size_t limit = kv_window_bytes / pair_bytes;
    if (!limit) throw std::runtime_error("one KV row exceeds prefetch budget");
    const auto rows = std::min(static_cast<std::size_t>(prefix), limit);
    // A logical position need not equal a physical slot. Enable this fast path
    // only when every row we will touch is dense and belongs to sequence 0.
    for (uint32_t i = 0; i < rows; ++i) {
        if (!cells.seq_has(i, 0) || cells.pos_get(i) != static_cast<int>(i))
            throw std::logic_error("KV window requires contiguous sequence-zero slots");
    }
    return rows;
}

// Defined beside llama_kv_cache. Returns eligible bytes, never a cache-hit count.
std::size_t visit_kv(llama_context *ctx, int prefix, bool hint);

} // namespace clover
