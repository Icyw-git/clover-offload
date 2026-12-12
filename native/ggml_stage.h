#pragma once

// Experimental standalone-runner adapter. One selected CPU MoE down projection,
// one CUDA device. GGML performs the quantized matmul unchanged.
#include "routed_batch.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>

extern "C" void clover_set_stage(int (*hook)(int, ggml_tensor *));

namespace clover {
namespace stage {

using Clock = std::chrono::steady_clock;
using Json = nlohmann::ordered_json;

inline void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
inline void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Arena {
    ggml_context *ctx = ggml_init({1024*1024, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;

    Arena() { require(ctx != nullptr, "ggml_init failed"); }
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;
    void allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        require(buffer != nullptr, "cannot allocate staging buffers");
    }
    ~Arena() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
};

// Cache the execution graph by tile length. Weights reside in a separate arena.
struct Graph {
    Arena storage;
    ggml_tensor *x, *ids, *y;
    ggml_cgraph *graph;

    Graph(ggml_backend_t backend, ggml_tensor *weights, int k, int count) {
        auto *ctx = storage.ctx;
        x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, weights->ne[0], k, count);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, count);
        y = ggml_mul_mat_id(ctx, weights, x, ids);
        graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, y);
        storage.allocate(backend);
        require(ggml_backend_supports_op(backend, y), "CUDA does not support this projection");
    }
};

struct Transfer {
    cudaStream_t stream{};
    void *pinned = nullptr;

    explicit Transfer(size_t bytes) {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto status = cudaMallocHost(&pinned, bytes);
        if (status != cudaSuccess) {
            cudaStreamDestroy(stream);
            cuda_check(status);
        }
    }
    ~Transfer() {
        cudaStreamDestroy(stream);
        cudaFreeHost(pinned);
    }

    // Called by a single copy worker. The lane owns its pinned staging allocation.
    void copy(const void *source, void *dest, size_t bytes) {
        cuda_check(cudaSetDevice(0));
        std::memcpy(pinned, source, bytes);
        cuda_check(cudaMemcpyAsync(dest, pinned, bytes, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaStreamSynchronize(stream));
    }
};

struct Stats {
    size_t calls = 0, tiles = 0, distinct = 0, demand = 0, issued = 0;
    size_t ready = 0, pending = 0;
    double wait_us = 0;
};

class Projection {
    ggml_backend_t backend;
    const unsigned char *base;
    size_t bytes;
    int layer;
    Arena storage;
    ggml_tensor *weights;
    std::map<int, std::unique_ptr<Graph>> graphs;
    Transfer transfer;
    ExpertCache cache; // drains its worker before the CUDA resources are destroyed

public:
    Stats stats;

    Projection(ggml_backend_t gpu, const ggml_tensor *src, int il, int slots)
        : backend(gpu), base(static_cast<const unsigned char *>(src->data)),
          bytes(src->nb[2]), layer(il),
          weights(ggml_new_tensor_3d(storage.ctx, src->type, src->ne[0], src->ne[1], slots)),
          transfer(bytes), cache(slots, [this](Expert e, size_t slot) {
              auto *dst = static_cast<unsigned char *>(weights->data) + slot*bytes;
              transfer.copy(base + e.id*bytes, dst, bytes);
          }) {
        require(weights->nb[2] == bytes, "expert storage stride changed");
        storage.allocate(backend);
    }

    void reset() {
        cache.reset();
        stats = {};
    }

    void run(ggml_tensor *dst, const Json *table, int budget) {
        auto *w = dst->src[0];
        auto *x = dst->src[1];
        auto *ids = dst->src[2];
        constexpr int k = 8;
        require(w->data == base && w->nb[2] == bytes && w->ne[2] == 256,
                "expert storage changed within a request");
        const int tokens = static_cast<int>(ids->ne[1]);
        require(ids->type == GGML_TYPE_I32 && ids->ne[0] == k && ids->ne[2] == 1 &&
                ids->ne[3] == 1 && tokens > 0 && tokens <= 32, "unexpected top-k layout");
        require(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                x->ne[0] == w->ne[0] && dst->ne[0] == w->ne[1] &&
                x->ne[1] == k && dst->ne[1] == k && x->ne[2] == tokens &&
                dst->ne[2] == tokens && x->ne[3] == 1 && dst->ne[3] == 1 &&
                ggml_is_contiguous(x) && ggml_is_contiguous(dst), "expected contiguous down projection");
        std::vector<int32_t> routes(tokens*k);
        const auto *raw = static_cast<const unsigned char *>(ids->data);
        for (int t=0; t<tokens; ++t)
            for (int j=0; j<k; ++j)
                std::memcpy(&routes[t*k+j], raw + t*ids->nb[1] + j*ids->nb[0], sizeof(int32_t));

        ++stats.calls;
        for (int start=0; start<tokens;) {
            auto *first = routes.data() + start*k;
            const int n = batch_tokens(first, tokens-start, k, 256, static_cast<int>(cache.capacity()));
            require(n > 0, "one token exceeds cache capacity");
            auto &g = graphs[n];
            if (!g) g = std::make_unique<Graph>(backend, weights, k, n);
            auto begin = Clock::now();
            RoutedBatch batch(cache, layer, first, n*k);
            batch.wait();
            stats.wait_us += std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
            stats.distinct += batch.distinct;
            stats.demand += batch.demands;
            stats.ready += batch.ready;
            stats.pending += batch.pending;
            ++stats.tiles;
            ggml_backend_tensor_set(g->x, static_cast<const unsigned char *>(x->data)+start*x->nb[2],
                                    0, ggml_nbytes(g->x));
            ggml_backend_tensor_set(g->ids, batch.remapped.data(), 0, ggml_nbytes(g->ids));
            if (table && start+n == tokens) {
                const auto anchor = std::to_string(anchor_expert(routes));
                const auto &ranking = table->contains(anchor) ? table->at(anchor) : table->at("default");
                std::vector<Expert> candidates;
                for (int e : ranking.get<std::vector<int>>()) {
                    require(e >= 0 && e < 256, "prediction outside expert range");
                    if (std::find(routes.begin(), routes.end(), e) == routes.end())
                        candidates.push_back({layer, e});
                }
                stats.issued += cache.prefetch(candidates, budget);
            }
            require(ggml_backend_graph_compute(backend, g->graph) == GGML_STATUS_SUCCESS,
                    "CUDA projection failed");
            ggml_backend_tensor_get(g->y, static_cast<unsigned char *>(dst->data)+start*dst->nb[2],
                                    0, ggml_nbytes(g->y));
            start += n; // graph completed, leases can safely be released
        }
    }

    Json finish() {
        auto begin = Clock::now();
        cache.drain();
        const double drain = std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        return {{"calls",stats.calls},{"tiles",stats.tiles},{"distinct",stats.distinct},
                {"demand",stats.demand},{"issued",stats.issued},{"slot_wait_us",stats.wait_us},
                {"prefetch_ready",stats.ready},{"prefetch_pending",stats.pending},
                {"prefetch_unused",stats.issued-stats.ready-stats.pending},
                {"drain_us",drain},{"weight_bytes",(stats.demand+stats.issued)*bytes},
                {"bytes_per_expert",bytes},{"weight_cache_bytes",bytes*cache.capacity()}};
    }
};

class Session {
    inline static Session *active = nullptr;
    std::unique_ptr<Projection> projection;
    ggml_backend_t gpu = nullptr;
    int layer = 0, slots = 0, budget = 0;
    std::string target;
    Json table;
    bool decoding = false;
    bool first_projection = false;

    // All CPU workers take the same branch. Only the leader accesses mutable state.
    static int hook(int ith, ggml_tensor *dst) noexcept {
        auto &s = *active;
        auto *w = dst->src[0];
        if (!s.decoding || s.target != w->name) return 0;
        if (ith != 0) return 1;
        try {
            if (!s.projection) {
                require(ggml_is_contiguous(w) && w->ne[2] == 256 && w->ne[3] == 1 &&
                        w->buffer && ggml_backend_buffer_is_host(w->buffer),
                        "expected plain CPU expert weights");
                s.projection = std::make_unique<Projection>(s.gpu, w, s.layer, s.slots);
            }
            s.projection->run(dst, s.first_projection && s.budget ? &s.table : nullptr, s.budget);
            s.first_projection = false;
            return 1;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "Clover projection failed: %s\n", e.what());
            std::abort(); // never unwind through GGML worker threads
        }
    }

public:
    Session() {
        const char *config = std::getenv("CLOVER_STAGE_CONFIG");
        if (!config) return;
        std::ifstream in(config);
        Json cfg = Json::parse(in);
        layer = cfg.at("layer").get<int>();
        slots = cfg.at("slots").get<int>();
        budget = cfg.at("budget").get<int>();
        require(layer >= 0 && layer < 40 && slots >= 8 && slots <= 256 && budget >= 0 &&
                budget <= slots, "bad staging configuration");
        target = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
        if (budget) table = cfg.at("ranking");
        cuda_check(cudaSetDevice(0));
        gpu = ggml_backend_init_by_name("CUDA0", nullptr);
        require(gpu != nullptr, "CUDA0 unavailable");
        active = this;
        clover_set_stage(hook);
    }
    ~Session() {
        if (gpu) {
            clover_set_stage(nullptr);
            active = nullptr;
            projection.reset();
            ggml_backend_free(gpu);
        }
    }

    static void begin_request() {
        if (active && active->projection) active->projection->reset();
    }
    static void begin_round(bool speculative) {
        if (!active) return;
        active->first_projection = speculative;
        active->decoding = true;
    }
    static Json finish_request() {
        if (!active) return nullptr;
        active->decoding = false;
        if (!active->projection) return nullptr;
        return active->projection->finish();
    }
};

} // namespace stage
} // namespace clover
