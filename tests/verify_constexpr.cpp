// Compile separately with C++17 to exhaust all legal draft/segment boundaries.
// Each assertion gets its own constexpr evaluation budget.
#include "../native/block_check.h"

template<int Width>
constexpr bool exhaustive_verification() {
    static_assert(clover::check_chunk_width(Width, false), "replay path");
    static_assert(clover::check_chunk_width(Width, true), "trim path");
    if constexpr (Width > 2) return exhaustive_verification<Width - 1>();
    return true;
}

static_assert(exhaustive_verification<32>());
