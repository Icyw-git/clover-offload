#pragma once

#include "width_policy.h"
#include <cstdint>

namespace clover {

// Bytes count distinct accesses per tile, then device misses, then DRAM misses.
// The demand-only path waits for the file worker, so read_us is part of wait_us.
struct Traffic {
    std::uint64_t access = 0, device = 0, file = 0;
    double wait_us = 0, read_us = 0;

    Traffic operator-(const Traffic &prev) const {
        return {access-prev.access, device-prev.device, file-prev.file,
                wait_us-prev.wait_us, read_us-prev.read_us};
    }
};

struct OffloadCost {
    int width;
    double continuation, core_us, access_bytes;
    double gpu_miss, host_miss, copy_us_per_byte, read_us_per_byte;
};

// Keep each width's calibration prior. Missing denominators supply no evidence.
struct RecentRate {
    double sum = 0, weight = 0;
    constexpr void observe(double numerator, double denominator) {
        sum *= 0.8;
        weight *= 0.8;
        if (denominator > 0) {
            sum += numerator / denominator;
            weight += 1;
        }
    }
    constexpr double estimate(double prior) const {
        return (4 * prior + sum) / (4 + weight);
    }
};

struct TransferRates {
    RecentRate gpu_miss, host_miss, copy_rate, read_rate;

    constexpr void observe(const Traffic &t) {
        gpu_miss.observe(t.device, t.access);
        host_miss.observe(t.file, t.device);
        copy_rate.observe(std::max(0.0, t.wait_us - t.read_us), t.device);
        read_rate.observe(t.read_us, t.file);
    }

    template<class Cost>
    constexpr double per_byte(const Cost &c) const {
        return gpu_miss.estimate(c.gpu_miss) *
               (copy_rate.estimate(c.copy_us_per_byte) +
                host_miss.estimate(c.host_miss) * read_rate.estimate(c.read_us_per_byte));
    }
};

struct OffloadFeedback {
    Feedback acceptance;
    TransferRates rates;

    constexpr void observe(int width, int accepted, const Traffic &t) {
        acceptance.observe(width, accepted);
        rates.observe(t);
    }

    constexpr double cost(const OffloadCost &c, int remaining) const {
        const double us = c.core_us + c.access_bytes * rates.per_byte(c);
        return us / acceptance.expected_tokens(c.width, c.continuation, remaining);
    }

    int choose(const std::vector<OffloadCost> &rows, int maximum, int remaining) const {
        int width = 0;
        double best = std::numeric_limits<double>::infinity();
        for (const auto &c : rows) {
            if (c.width < 2 || c.width > maximum) continue;
            const double score = cost(c, remaining);
            if (score < best || (score == best && c.width < width)) {
                best = score;
                width = c.width;
            }
        }
        if (!width) throw std::runtime_error("no valid block width");
        return width;
    }
};
} // namespace clover
