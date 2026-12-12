#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace clover {

// The prefix counts KV inputs. The verifier's new pending token is not in KV.
enum class BlockStatus { Active, ToCache, InCache };
enum class Phase { Idle, Draft, Verify, Replay, Trim, Keep, AR };

struct VerifyStats {
    std::int64_t calls = 0, rows = 0, replay_rows = 0, trimmed_rows = 0;
};

// A single draft window can contain multiple ordered causal verification blocks.
// [0, begin_) passed verification but becomes durable only on commit().
class BlockState {
    int chunk_;
    int draft_k_; // Zero preserves the model's default.
    bool adaptive_ = false;
    int begin_ = 0;
    VerifyStats stats_;
    int prefix_;
    int width_ = 0;
    int keep_ = 0;
    Phase phase_ = Phase::Idle;

    constexpr void start(int pos, int width, Phase phase) {
        if (phase_ != Phase::Idle || prefix_ != pos)
            throw std::logic_error("block must start at the committed prefix");
        begin_ = 0;
        width_ = width;
        phase_ = phase;
    }

public:
    explicit constexpr BlockState(int prefix, int chunk = 0, int draft_k = 0)
        : chunk_(chunk), draft_k_(draft_k), prefix_(prefix) {
        if (chunk < 0 || chunk > 32) throw std::invalid_argument("CLOVER_VERIFY_CHUNK must be 0..32");
        if (draft_k < 0 || draft_k > 8) throw std::invalid_argument("CLOVER_DRAFT_K must be 0..8");
    }

    constexpr int draft_k() const { return draft_k_; }
    constexpr int projection_k() const {
        return phase_ == Phase::Draft && draft_k_ ? draft_k_ : 8;
    }

    void select_chunk(int chunk) {
        if (phase_ != Phase::Idle) throw std::logic_error("cannot change a running verifier");
        chunk_ = chunk;
        adaptive_ = true;
    }
    constexpr int reported_chunk() const { return adaptive_ ? -1 : chunk_; }
    constexpr int chunk() const { return chunk_; }
    constexpr bool segmented() const { return chunk_ > 0 && chunk_ < width_; }
    constexpr int verify_end() const {
        return segmented() ? std::min(begin_ + chunk_, width_) : width_;
    }
    constexpr int kv_prefix() const { return phase_ == Phase::Verify ? prefix_ + begin_ : prefix_; }
    constexpr const VerifyStats &stats() const { return stats_; }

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

    // Local logits restart at zero on every decode. Proposal and penalty
    // indices span the whole draft, including the next block's first token.
    template<class Tokens, class Decode, class Predict, class Token>
    constexpr int verify_chunks(const Tokens &tokens, Decode decode, Predict predict, Token &pending) {
        if (phase_ != Phase::Verify) throw std::logic_error("verification requires a restored prefix");
        for (;;) {
            const int end = verify_end();
            decode(begin_, end);
            for (int row = begin_; row < end; ++row) {
                const auto next = predict(row - begin_, row);
                if (row + 1 == width_ || next != tokens[row + 1]) {
                    pending = next;
                    return row;
                }
            }
            begin_ = end;
        }
    }

    constexpr void accept(int n, bool rollback) {
        if (phase_ != Phase::Verify || n < begin_ || n >= verify_end())
            throw std::logic_error("invalid accepted prefix");
        keep_ = 1 + n;
        phase_ = keep_ == verify_end() ? Phase::Keep : (rollback ? Phase::Trim : Phase::Replay);
    }

    constexpr void ar(int pos) {
        start(pos, 1, Phase::AR);
        keep_ = 1;
    }

    // Called only after the upstream trim, replay, or single-token decode succeeds.
    constexpr void commit() {
        if (status() != BlockStatus::ToCache) throw std::logic_error("no verified prefix");
        if (phase_ != Phase::AR) {
            stats_.calls += segmented() ? begin_ / chunk_ + 1 : 1;
            stats_.rows += verify_end();
            if (phase_ == Phase::Replay) stats_.replay_rows += keep_;
            if (phase_ == Phase::Trim) stats_.trimmed_rows += verify_end() - keep_;
        }
        prefix_ += keep_;
        phase_ = Phase::Idle;
    }
};

} // namespace clover
