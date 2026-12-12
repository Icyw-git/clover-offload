#pragma once

#include "offload_policy.h"
#include <array>

namespace clover {

// Index by the accepted proposal count. The entry includes the whole round,
// including draft, repeated verifier calls, and any prefix replay.
struct ChunkCost {
    int chunk = 0;
    double gpu_miss = 0, host_miss = 0, copy_us_per_byte = 0, read_us_per_byte = 0;
    std::array<double, 32> core_us{}, access_bytes{};
};

struct ChunkProfile {
    int width = 0;
    std::array<double, 32> prior{};
    std::vector<ChunkCost> candidates;
};

struct ChunkFeedback {
    TransferRates rates;
    std::array<double, 32> recent{};

    constexpr void observe(int accepted, const Traffic &traffic) {
        for (double &weight : recent) weight *= 0.8;
        recent[accepted] += 1;
        rates.observe(traffic);
    }

    constexpr double estimate(const ChunkCost &c, int width, const double *prior) const {
        const double transfer = rates.per_byte(c);
        double sum = 0, mass = 0;
        for (int n = 0; n < width; ++n) {
            const double weight = 2 * prior[n] + recent[n];
            sum += weight * (c.core_us[n] + c.access_bytes[n] * transfer);
            mass += weight;
        }
        return sum / mass;
    }

    // Same width and greedy acceptance across arms. Expected committed length
    // is common to all candidates, so minimize expected microseconds per round.
    template<class Candidates>
    constexpr int choose(int width, const double *prior, const Candidates &candidates) const {
        int chunk = 0;
        double best = std::numeric_limits<double>::infinity();
        for (const auto &c : candidates) {
            const double us = estimate(c, width, prior);
            if (us < best || (us == best && c.chunk < chunk)) {
                best = us;
                chunk = c.chunk;
            }
        }
        return chunk;
    }

    int choose(const ChunkProfile &p) const {
        return choose(p.width, p.prior.data(), p.candidates);
    }
};
} // namespace clover
