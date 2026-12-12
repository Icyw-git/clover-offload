#pragma once

#include "block_state.h"
#include "../src/kv_window.h"
#include <cstdlib>
#include <cstring>

namespace clover {

class KvProbe {
    bool enabled_ = false;
    bool prefetch_ = false;

public:
    std::size_t checks = 0, windows = 0, eligible_bytes = 0;

    explicit KvProbe(const char *mode = nullptr) {
        if (!mode || std::strcmp(mode, "off") == 0) return;
        prefetch_ = std::strcmp(mode, "prefetch") == 0;
        if (!prefetch_ && std::strcmp(mode, "check") != 0)
            throw std::invalid_argument("CLOVER_KV must be off, check or prefetch");
        enabled_ = true;
    }

    const char *mode() const { return enabled_ ? (prefetch_ ? "prefetch" : "check") : "off"; }
    std::size_t hinted_bytes() const { return prefetch_ ? eligible_bytes : 0; }

    void visit(llama_context *ctx, const BlockState &block) {
        if (!enabled_) return;
        // After commit only validate metadata. Hint just before an actual decode.
        const bool decode = block.phase() != Phase::Idle;
        const auto bytes = visit_kv(ctx, block.kv_prefix(), decode && prefetch_);
        ++checks;
        if (decode) {
            ++windows;
            eligible_bytes += bytes;
        }
    }
};

} // namespace clover
