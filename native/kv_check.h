#pragma once

#include "../../src/llama-kv-cells.h"
#include "../../src/kv_window.h"

namespace clover {

// Exercise the same physical-slot metadata as the cache without loading a model.
inline void check_kv_cells() {
    llama_kv_cells cells;
    cells.resize(16);
    auto append = [&](int slot, int pos, int seq) {
        cells.pos_set(slot, pos);
        cells.seq_add(slot, seq);
    };
    auto expect = [&](int prefix, size_t rows) {
        if (prefix_rows(cells, prefix, 4096) != rows)
            throw std::runtime_error("wrong KV window length");
    };
    auto reject = [&](int prefix) {
        try {
            prefix_rows(cells, prefix, 4096);
        } catch (const std::logic_error &) {
            return;
        }
        throw std::runtime_error("unsafe KV window accepted");
    };

    expect(0, 0);
    for (int i = 0; i < 12; ++i) append(i, i, 0);
    expect(12, 8);
    reject(5); // preview suffix still present
    for (int i = 5; i < 12; ++i) cells.seq_rm(i, 0);
    expect(5, 5);
    cells.seq_rm(2, 0);
    append(9, 2, 0);
    reject(5); // same logical positions, noncontiguous physical rows
    cells.reset();
    append(0, 0, 1);
    append(1, 1, 0);
    reject(2); // another sequence owns the first slot
    cells.reset();
    append(0, 0, 0);
    expect(1, 1);
}

} // namespace clover
