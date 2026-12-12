#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace clover {

// Each row describes one complete draft + verify (+ possible replay) round.
// Non-copy compute and actual transfer stalls must not be counted twice.
struct WidthCost {
    int width;
    double compute_us;
    double accesses;
    double hit_rate;
    double hidden_us;
    double continuation;
};

inline std::vector<WidthCost> read_profile(const char *path) {
    std::ifstream in(path);
    std::vector<WidthCost> rows;
    WidthCost item{};
    while (in >> std::ws && !in.eof()) {
        if (!(in >> item.width >> item.compute_us >> item.accesses >> item.hit_rate >>
              item.hidden_us >> item.continuation) ||
            item.width < 2 || item.width > 32 || item.compute_us <= 0 || item.accesses < 0 ||
            item.hit_rate < 0 || item.hit_rate > 1 || item.hidden_us < 0 ||
            item.hidden_us > item.compute_us || item.continuation < 0 || item.continuation > 1) {
            throw std::runtime_error("invalid width profile");
        }
        rows.push_back(item);
    }
    if (rows.empty()) throw std::runtime_error("empty or unreadable width profile");
    return rows;
}

struct Feedback {
    double successes = 0;
    double trials = 0;
    // Count only the observed prefix and the first rejection. The rest is censored.
    constexpr void observe(int width, int accepted) {
        successes = 0.8 * successes + accepted;
        trials = 0.8 * trials + accepted + (accepted < width - 1 ? 1 : 0);
    }

    constexpr double expected_tokens(int width, double continuation, int remaining) const {
        const double p = (8 * continuation + successes) / (8 + trials);
        double yield = 1.0;
        for (int j = 1; j < std::min(remaining, width); ++j) yield = 1 + p * yield;
        return yield;
    }

    constexpr double cost(const WidthCost &row, double transfer_us, int remaining) const {
        const double copy = row.accesses * (1 - row.hit_rate) * transfer_us;
        return (row.compute_us + std::max(0.0, copy - row.hidden_us)) /
               expected_tokens(row.width, row.continuation, remaining);
    }
};

class WidthPolicy {
    std::vector<WidthCost> rows;
    double transfer_us;
    Feedback history;
public:
    WidthPolicy(std::vector<WidthCost> costs, double copy_us)
        : rows(std::move(costs)), transfer_us(copy_us) {}

    void observe(int width, int accepted) { history.observe(width, accepted); }

    int choose(int max_width, int remaining) const {
        double best = std::numeric_limits<double>::infinity();
        int choice = 0;
        for (const auto &row : rows) {
            if (row.width > max_width) continue;
            const double cost = history.cost(row, transfer_us, remaining);
            if (cost < best || (cost == best && row.width < choice)) {
                best = cost;
                choice = row.width;
            }
        }
        if (!choice) throw std::runtime_error("no candidate within runner width");
        return choice;
    }
};
} // namespace clover
