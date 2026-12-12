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

constexpr bool draft_k_test() {
    for (int k = 0; k <= 8; ++k) {
        BlockState state(0, 0, k);
        state.draft(0, 8);
        if (state.projection_k() != (k ? k : 8)) return false;
        state.verify();
        if (state.projection_k() != 8) return false;
        state.accept(1, false);
        if (state.phase() != Phase::Replay || state.projection_k() != 8) return false;
        state.commit();
        state.ar(2);
        if (state.projection_k() != 8) return false;
    }
    return true;
}
static_assert(draft_k_test(), "reduced top-k is confined to draft");

// A synthetic greedy verifier selects the proposal until row 'stop'.
// It can only inspect rows from the most recently decoded chunk.
constexpr bool check_chunks(int width, int chunk, int stop, bool rollback) {
    int tokens[32] = {};
    for (int i = 0; i < width; ++i) tokens[i] = 100 + i;
    BlockState state(7, chunk);
    state.draft(7, width);
    state.verify();
    int first = 0, decoded = 0, calls = 0, pending = 0;
    bool valid = true;
    auto decode = [&](int begin, int end) {
        valid = valid && begin == decoded && state.kv_prefix() == 7 + begin &&
                state.prefix() == 7 && end == std::min(width, begin + chunk);
        first = begin;
        decoded = end;
        ++calls;
    };
    auto predict = [&](int local, int global) {
        valid = valid && local + first == global && global < decoded && global <= stop;
        return global == stop ? -1 : tokens[global + 1];
    };
    const int n = state.verify_chunks(tokens, decode, predict, pending);
    if (!valid || pending != -1 || n != stop || calls != 1 + stop / chunk) return false;
    state.accept(n, rollback);
    const int keep = stop + 1;
    const int excess = decoded - keep;
    const Phase expected = !excess ? Phase::Keep : (rollback ? Phase::Trim : Phase::Replay);
    if (state.phase() != expected || state.prefix() != 7) return false;
    state.commit();
    const auto &s = state.stats();
    if (state.prefix() != 7 + keep || s.calls != calls || s.rows != decoded ||
        s.trimmed_rows != (rollback ? excess : 0) ||
        s.replay_rows != (!rollback && excess ? keep : 0)) return false;
    state.ar(7 + keep);
    state.commit();
    return state.kv_prefix() == 8 + keep && s.rows == decoded;
}

constexpr bool check_chunk_width(int width, bool rollback) {
    for (int chunk = 1; chunk < width; ++chunk)
        for (int stop = 0; stop < width; ++stop)
            if (!check_chunks(width, chunk, stop, rollback)) return false;
    return true;
}

static_assert(check_chunk_width(8, false) && check_chunk_width(9, true), "chunk boundaries");
static_assert(check_chunks(32, 1, 31, false) && check_chunks(32, 7, 28, true), "long window");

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
    for (int width = 2; width <= 32; ++width)
        if (!check_chunk_width(width, false) || !check_chunk_width(width, true))
            throw std::runtime_error("segmented verification mismatch");
    if (!block_test()) throw std::runtime_error("committed prefix mismatch");
}

} // namespace clover
