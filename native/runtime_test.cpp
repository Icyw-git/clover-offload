#include "block_check.h"
#include "kv_window.h"
#include "expert_cache.h"
#include "file_cache.h"
#include <sstream>
#include "routed_batch.h"
#include "width_policy.h"
#include "chunk_policy.h"

#include <array>
#include <atomic>
#include <iostream>
#include <string>

using namespace clover;

struct TestCells {
    int length;
    int hole = -1;
    int shifted = -1;
    constexpr int seq_pos_max(int) const { return length - 1; }
    constexpr uint32_t get_used() const { return static_cast<uint32_t>(length); }
    constexpr bool seq_has(uint32_t i, int seq) const {
        return seq == 0 && static_cast<int>(i) != hole;
    }
    constexpr int pos_get(uint32_t i) const {
        return static_cast<int>(i) + (static_cast<int>(i) == shifted);
    }
};

constexpr bool window_test() {
    for (int length = 0; length <= 128; ++length) {
        for (size_t bytes : {256, 1024, 3072, 32768}) {
            const auto rows = prefix_rows(TestCells{length}, length, bytes);
            if (rows > static_cast<size_t>(length) || rows * bytes > kv_window_bytes) return false;
            if (rows != static_cast<size_t>(length) && (rows + 1) * bytes <= kv_window_bytes) return false;
        }
    }
    return true;
}
static_assert(window_test(), "KV hint exceeds budget or committed prefix");

static void invalid_window_test() {
    // Stale draft suffix, missing slot, and a non-identity slot mapping.
    for (auto cells : {TestCells{11}, TestCells{10, 3}, TestCells{10, -1, 4}}) {
        try {
            prefix_rows(cells, 10, 1024);
        } catch (const std::logic_error &) {
            continue;
        }
        throw std::runtime_error("unsafe KV window accepted");
    }
}

constexpr bool chunk_test() {
    constexpr double prior[] = {0.5, 0.5};
    ChunkCost full, split;
    full.core_us = {10, 10};
    split.core_us = {5, 18};
    full.access_bytes = {1000, 1000};
    split.access_bytes = {100, 1000};
    ChunkFeedback history;
    auto prefer_split = [&] {
        return history.estimate(split, 2, prior) < history.estimate(full, 2, prior);
    };
    if (prefer_split()) return false;
    history.observe(0, {});
    if (!prefer_split()) return false;
    history.observe(1, {});
    if (prefer_split()) return false;
    history = {};
    history.observe(1, {1000, 1000, 1000, 5000, 4000});
    return prefer_split();
}
static_assert(chunk_test(), "chunk selection must respond to both history and transfer cost");

constexpr bool offload_test() {
    constexpr OffloadCost narrow{4,.95,100,1000,.5,.5,.01,.01};
    constexpr OffloadCost wide{16,.95,150,4000,.5,.5,.01,.01};
    OffloadFeedback h;
    if (h.cost(wide, 64) >= h.cost(narrow, 64)) return false;
    if (h.cost(wide, 1) <= h.cost(narrow, 1)) return false;
    // Full acceptance, but now every byte needs a slow file read.
    h.observe(16, 15, {4000,4000,4000,40040,40000});
    if (h.cost(wide, 64) <= h.cost(narrow, 64)) return false;
    h = {};
    for (int i=0; i<8; ++i) h.observe(16, 0, {4000,0,0,0,0});
    return h.cost(wide,64) > h.cost(narrow,64);
}
static_assert(offload_test(), "offload-sensitive width decision");

constexpr bool score_test() {
    constexpr WidthCost small{4,100,10,0.9,0,0.9}, large{16,150,60,0.8,0,0.9};
    Feedback h;
    if (h.cost(large,1,64) >= h.cost(small,1,64)) return false;
    if (h.cost(large,100,64) <= h.cost(small,100,64)) return false;
    if (h.cost(large,1,1) <= h.cost(small,1,1)) return false;
    for (int i=0; i<20; ++i) h.observe(16,0);
    if (h.cost(large,1,64) <= h.cost(small,1,64)) return false;
    for (int i=0; i<10; ++i) h.observe(4,3);
    return h.cost(large,1,64) < h.cost(small,1,64);
}
static_assert(score_test(), "width policy feedback or copy cost regression");
constexpr int32_t sample_routes[] = {0, 1, 1, 2, 2, 3, 3, 4};
static_assert(batch_tokens(sample_routes, 4, 2, 5, 3) == 2, "stop before exceeding capacity");
static_assert(batch_tokens(sample_routes+4, 2, 2, 5, 3) == 2, "tail partition");
static_assert(batch_tokens(sample_routes, 4, 2, 5, 5) == 4, "full fit");

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void cache_test() {
    std::atomic<int> calls{0};
    std::array<int, 2> memory{};
    std::promise<void> go;
    auto gate = go.get_future().share();
    ExpertCache cache(2, [&](Expert key, std::size_t slot) {
        gate.wait();
        ++calls;
        memory.at(slot) = 1000 * key.layer + key.id;
    });
    auto a = cache.acquire({0, 3});
    auto duplicate = cache.acquire({0, 3});
    auto b = cache.acquire({1, 3});
    const bool pending = a == duplicate && !b->complete() && !cache.acquire({0, 4});
    go.set_value();
    check(pending, "single-flight or pending protection");
    check(memory.at(a->wait()) == 3 && memory.at(b->wait()) == 1003 && calls == 2,
          "layer identity and copy count");
    check(!cache.acquire({0, 4}), "leased slot evicted");
    const auto slot = b->index;
    b.reset();
    check(cache.prefetch({{0, 3}, {0, 4}, {0, 5}}, 1) == 1, "prefetch budget");
    auto c = cache.acquire({0, 4});
    check(c->wait() == slot && memory.at(slot) == 4 && calls == 3, "slot reuse");
}

static void error_test() {
    ExpertCache cache(1, [](Expert, std::size_t) { throw std::runtime_error("copy failed"); });
    try {
        cache.acquire({0, 1})->wait();
    } catch (const std::runtime_error &e) {
        check(std::string(e.what()) == "copy failed", "wrong copy exception");
        return;
    }
    throw std::runtime_error("lost copy failure");
}

static void projection_test() {
    // A dense two-channel oracle. Different weights and inputs per route expose
    // accidental permutation of tokens, top-k positions or resident IDs.
    std::array<std::array<int, 2>, 3> device{};
    ExpertCache cache(3, [&](Expert key, std::size_t slot) {
        device[slot] = {key.id+1, 2*key.id+3};
    });
    check(cache.prefetch({{0,2},{0,4},{0,0}},3)==3, "seed cache");
    cache.drain();
    for (int t=0; t<4;) {
        const int n = batch_tokens(sample_routes+2*t, 4-t, 2, 5, 3);
        RoutedBatch batch(cache, 0, sample_routes+2*t, 2*n);
        batch.wait();
        if (!t) check(batch.demands==1 && batch.ready==2, "preserve hits before loading a miss");
        else check(batch.ready==0, "evicted or previously consumed prefetch counted again");
        for (int j=0; j<2*n; ++j) {
            const int id = sample_routes[2*t+j];
            const auto &w = device.at(batch.remapped.at(j));
            const int x = 1 + 2*t + j;
            check(w[0]*x+w[1] == (id+1)*x + 2*id+3, "mapped projection mismatch");
        }
        check(!cache.acquire({0, 9}), "in-use batch evicted");
        t += n;
    }
    cache.reset();
    check(!cache.resident({0, 3}), "request isolation");
    check(anchor_expert({3,1,1,3})==3, "anchor ties must use first occurrence");
}

static void claim_test() {
    ExpertCache cache(4, [](Expert, std::size_t) {});
    cache.prefetch({{0, 1}, {0, 2}}, 2);
    cache.prefetch({{0, 3}}, 1);
    cache.drain();
    const int32_t ids[] = {1, 3, 3};
    RoutedBatch batch(cache, 0, ids, 3);
    check(batch.ready == 2 && batch.latest_ready == 1, "mixed prefetch rounds");
    cache.prefetch({}, 1);
    const int32_t more[] = {1, 2};
    RoutedBatch next(cache, 0, more, 2);
    check(next.ready == 1 && !next.latest_ready, "empty prediction and repeated hits");
}

static void pending_test() {
    std::promise<void> go;
    auto gate = go.get_future().share();
    ExpertCache cache(1, [&](Expert, std::size_t) { gate.wait(); });
    cache.prefetch({{0, 1}}, 1);
    const int32_t ids[] = {1, 1};
    RoutedBatch batch(cache, 0, ids, 2);
    go.set_value();
    batch.wait();
    check(batch.pending == 1 && !batch.ready && !batch.demands, "late copy double counted");
}

static void shared_queue_test() {
    auto lane = std::make_shared<CopyQueue>();
    std::vector<Expert> order;
    auto record = [&](Expert e, size_t) { order.push_back(e); };
    ExpertCache a(2, record, lane);
    {
        ExpertCache b(1, record, lane);
        a.prefetch({{1, 7}}, 1);
        b.acquire({2, 7});
        // Destruction waits for b, even though a still owns the worker.
    }
    check(order == std::vector<Expert>{{1, 7}, {2, 7}}, "cross-layer FIFO or lifetime");
    check(a.resident({1, 7}) && !a.resident({2, 7}), "layer cache leakage");
    a.acquire({1, 8})->wait();
    check(order.size() == 3, "shared copy worker stopped early");
}

static void file_cache_test() {
    // Four bytes of metadata, then two tiny layers. IDs 0..7 are permuted in the graph.
    auto file = std::make_unique<std::istringstream>("headABCDEFGHabcdefgh");
    FileCache host(std::move(file), 8, 4);
    FileStats stats;
    std::array<char, 8> device{};
    auto send = [&](size_t slot, const char *data) { device.at(slot) = *data; };
    const int32_t ids[] = {5, 2, 4, 0, 1, 7, 6, 3};
    for (int il : {0, 0, 1}) {
        ExpertCache cache(8, [&](const Copies &copies) {
            host.fetch(copies, 4 + il*8, 1, stats, send);
        });
        RoutedBatch batch(cache, il, ids, 8);
        batch.wait();
        for (int j = 0; j < 8; ++j)
            check(device.at(batch.remapped[j]) == (il ? 'a' : 'A') + ids[j],
                  "wrong file offset or merged slot");
    }
    check(stats.dram_hits == 8 && stats.file_reads == 4 && stats.file_bytes == 16,
          "file cache counts");
    check(host.resident_bytes() == 8, "global host budget");
    host.reset();
    check(host.resident_bytes() == 0, "host cache survives reset");
    ExpertCache truncated(1, [&](const Copies &copies) {
        host.fetch(copies, 20, 1, stats, send);
    });
    try {
        truncated.acquire({0, 0})->wait();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("short file read not propagated");
}

static void width_test() {
    std::vector<WidthCost> costs{{4,100,10,0.9,0,0.9}, {16,150,60,0.8,0,0.9}};
    WidthPolicy fast(costs, 1), slow(costs, 100);
    check(fast.choose(16, 64) == 16 && slow.choose(16, 64) == 4, "bandwidth response");
    check(fast.choose(16, 1) == 4 && fast.choose(4, 64) == 4, "tail or maximum");
    for (int i = 0; i < 20; ++i) fast.observe(16, 0);
    check(fast.choose(16, 64) == 4, "rejection feedback");
    for (int i = 0; i < 10; ++i) fast.observe(4, 3);
    check(fast.choose(16, 64) == 16, "recovery");
}

int main(int argc, char **argv) {
    check_block_control();
    invalid_window_test();
    cache_test();
    projection_test();
    claim_test();
    pending_test();
    shared_queue_test();
    file_cache_test();
    error_test();
    width_test();
    if (argc == 2) {
        WidthPolicy policy(read_profile(argv[1]), 10);
        std::cout << "Example width " << policy.choose(32, 128) << '\n';
    }
    std::cout << "native checks passed\n";
}
