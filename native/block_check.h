#pragma once

#include "block_state.h"
#include <initializer_list>

namespace clover {

constexpr bool block_test() {
    BlockState state(11);
    int pos = 11;
    for (int width = 2; width <= 32; ++width) {
        for (int n = 0; n < width; ++n) {
            for (bool rollback : {false, true}) {
                state.draft(pos, width);
                if (state.phase() != Phase::Draft || state.status() != BlockStatus::Active) return false;
                state.verify();
                if (state.phase() != Phase::Verify || state.prefix() != pos) return false;
                state.accept(n, rollback);
                const auto expected = n == width - 1 ? Phase::Keep : (rollback ? Phase::Trim : Phase::Replay);
                if (state.phase() != expected || state.status() != BlockStatus::ToCache ||
                    state.prefix() != pos) return false;
                state.commit();
                pos += n + 1;
                if (state.status() != BlockStatus::InCache || state.prefix() != pos) return false;
            }
        }
    }
    state.ar(pos);
    if (state.phase() != Phase::AR) return false;
    state.commit();
    return state.prefix() == pos + 1;
}
static_assert(block_test(), "speculative prefix and block lifecycle");

inline void check_block_control() {
    BlockState state(5);
    auto rejected = [](auto op) {
        try { op(); } catch (const std::logic_error &) { return; }
        throw std::runtime_error("invalid block transition accepted");
    };
    rejected([&] { state.draft(6, 4); });
    state.draft(5, 4);
    rejected([&] { state.commit(); });
    state.verify();
    rejected([&] { state.accept(4, false); });
    state.accept(0, false);
    rejected([&] { state.draft(6, 4); });
    state.commit();
    rejected([&] { state.commit(); });
    if (!block_test()) throw std::runtime_error("committed prefix mismatch");
}

} // namespace clover
