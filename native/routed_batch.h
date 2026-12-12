#pragma once

#include "expert_cache.h"
#include <array>
#include <cstdint>

namespace clover {

// IDs are packed as [token][route]. Never split one token's top-k across graphs.
constexpr int batch_tokens(const int32_t *ids, int tokens, int k, int experts, int capacity) {
    bool seen[256]{};
    int count = 0;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < k; ++j) {
            int id = ids[t*k+j];
            if (id < 0 || id >= experts || id >= 256)
                throw std::out_of_range("invalid routed expert ID");
            if (!seen[id]) {
                seen[id] = true;
                if (++count > capacity) return t;
            }
        }
    }
    return tokens;
}

// The returned leases pin every slot referenced by the remapped graph.
struct RoutedBatch {
    std::array<Lease, 256> pins{};
    std::vector<int32_t> remapped;
    int demands = 0;
    int distinct = 0;
    int ready = 0;
    int pending = 0;

    RoutedBatch(ExpertCache &cache, int layer, const int32_t *ids, int size) {
        // Protect all hits before a miss can evict a required expert.
        for (int j = 0; j < size; ++j) {
            const int id = ids[j];
            if (pins.at(id)) continue;
            pins.at(id) = cache.resident({layer, id});
            if (pins[id] && cache.claim_prefetch(pins[id])) {
                if (pins[id]->complete()) ++ready;
                else ++pending;
            }
        }
        bool touched[256]{};
        remapped.reserve(size);
        for (int j = 0; j < size; ++j) {
            const int id = ids[j];
            if (!touched[id]) {
                touched[id] = true;
                ++distinct;
                if (!pins[id]) ++demands;
                auto lease = cache.acquire({layer, id});
                if (!lease) {
                    // An unrelated speculative copy may still own the last free slot.
                    cache.drain();
                    lease = cache.acquire({layer, id});
                    if (!lease) throw std::logic_error("batch exceeds available cache slots");
                }
                pins[id] = std::move(lease);
            }
            remapped.push_back(static_cast<int32_t>(pins[id]->index));
        }
    }

    void wait() const {
        for (const auto &s : pins) if (s) s->wait();
    }
};

inline int anchor_expert(const std::vector<int32_t> &ids) {
    std::array<int, 256> freq{};
    for (int e : ids) ++freq.at(e);
    int best = ids.front();
    for (int e : ids) if (freq[e] > freq[best]) best = e;
    return best;
}

} // namespace clover
