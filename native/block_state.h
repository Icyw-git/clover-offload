#pragma once

#include <stdexcept>

namespace clover {

// Diffulex block lifecycle, specialized to one speculative block in sequence 0.
// The prefix counts KV inputs. The verifier's new pending token is not in KV.
enum class BlockStatus { Active, ToCache, InCache };
enum class Phase { Idle, Draft, Verify, Replay, Trim, Keep, AR };

class BlockState {
    int prefix_;
    int width_ = 0;
    int keep_ = 0;
    Phase phase_ = Phase::Idle;

    constexpr void start(int pos, int width, Phase phase) {
        if (phase_ != Phase::Idle || prefix_ != pos)
            throw std::logic_error("block must start at the committed prefix");
        width_ = width;
        phase_ = phase;
    }

public:
    explicit constexpr BlockState(int prefix) : prefix_(prefix) {}

    constexpr Phase phase() const { return phase_; }
    constexpr int prefix() const { return prefix_; }
    constexpr BlockStatus status() const {
        if (phase_ == Phase::Idle) return BlockStatus::InCache;
        if (phase_ == Phase::Draft || phase_ == Phase::Verify) return BlockStatus::Active;
        return BlockStatus::ToCache;
    }

    constexpr void draft(int pos, int width) {
        if (width < 2) throw std::logic_error("draft needs at least one proposal");
        start(pos, width, Phase::Draft);
    }

    constexpr void verify() {
        if (phase_ != Phase::Draft) throw std::logic_error("verification requires a draft");
        phase_ = Phase::Verify;
    }

    constexpr void accept(int n, bool rollback) {
        if (phase_ != Phase::Verify || n < 0 || n >= width_)
            throw std::logic_error("invalid accepted prefix");
        keep_ = 1 + n;
        phase_ = keep_ == width_ ? Phase::Keep : (rollback ? Phase::Trim : Phase::Replay);
    }

    constexpr void ar(int pos) {
        start(pos, 1, Phase::AR);
        keep_ = 1;
    }

    // Called only after the upstream trim, replay, or single-token decode succeeds.
    constexpr void commit() {
        if (status() != BlockStatus::ToCache) throw std::logic_error("no verified prefix");
        prefix_ += keep_;
        phase_ = Phase::Idle;
    }
};

} // namespace clover
