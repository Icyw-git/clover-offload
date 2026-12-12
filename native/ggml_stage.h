#pragma once

// Experimental standalone-runner adapter. Selected CPU MoE down projections,
// one CUDA device. GGML performs the quantized matmul unchanged.
#include "block_state.h"
#include "routed_batch.h"
#include "chunk_policy.h"
#include "file_cache.h"
#include "ggml.h"
#include "gguf.h"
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
    std::shared_ptr<CopyQueue> queue = std::make_shared<CopyQueue>();
    std::unique_ptr<FileCache> file;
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
    size_t first_ready = 0, first_pending = 0;
    size_t draft = 0, verify = 0, replay = 0, ar = 0;
    size_t draft_loads = 0, verify_loads = 0, replay_loads = 0, ar_loads = 0;
    size_t draft_routes = 0, target_routes = 0;
    double wait_us = 0;
};

class Projection {
    ggml_backend_t backend;
    const unsigned char *base;
    size_t bytes;
    int layer;
    Arena storage;
    ggml_tensor *weights;
    std::map<std::pair<int, int>, std::unique_ptr<Graph>> graphs;
    std::shared_ptr<Transfer> transfer;
    FileStats io;
    ExpertCache cache; // drain before destroying io or CUDA storage
    bool after_draft = false;

public:
    Stats stats;

    Projection(ggml_backend_t gpu, const ggml_tensor *src, int il, int slots,
               std::shared_ptr<Transfer> lane = {}, std::uint64_t offset = 0)
        : backend(gpu), base(static_cast<const unsigned char *>(src->data)),
          bytes(src->nb[2]), layer(il),
          weights(ggml_new_tensor_3d(storage.ctx, src->type, src->ne[0], src->ne[1], slots)),
          transfer(lane ? std::move(lane) : std::make_shared<Transfer>(bytes)),
          cache(slots, [this, offset](const Copies &copies) {
              auto send = [&](std::size_t slot, const void *source) {
                  auto *dst = static_cast<unsigned char *>(weights->data) + slot*bytes;
                  transfer->copy(source, dst, bytes);
              };
              if (transfer->file) {
                  transfer->file->fetch(copies, offset, bytes, io, send);
              } else {
                  for (auto item : copies) send(item.slot, base + item.key.id*bytes);
              }
          }, transfer->queue) {
        require(weights->nb[2] == bytes, "expert storage stride changed");
        storage.allocate(backend);
    }

    void reset() {
        cache.reset();
        after_draft = false;
        stats = {};
        io = {};
    }

    void run(ggml_tensor *dst, const Json *table, int budget, int k = 8) {
        auto *w = dst->src[0];
        auto *x = dst->src[1];
        auto *ids = dst->src[2];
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
            auto &g = graphs[{n, k}];
            if (!g) g = std::make_unique<Graph>(backend, weights, k, n);
            auto begin = Clock::now();
            RoutedBatch batch(cache, layer, first, n*k);
            batch.wait();
            stats.wait_us += std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
            stats.distinct += batch.distinct;
            stats.demand += batch.demands;
            stats.ready += batch.ready;
            stats.pending += batch.pending;
            // This layer issues at the end of draft. Only the next tile has
            // the first verifier deadline, including when verification is split.
            if (after_draft) {
                stats.first_ready += batch.latest_ready;
                stats.first_pending += batch.latest_pending;
                after_draft = false;
            }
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
                after_draft = true;
            }
            require(ggml_backend_graph_compute(backend, g->graph) == GGML_STATUS_SUCCESS,
                    "CUDA projection failed");
            ggml_backend_tensor_get(g->y, static_cast<unsigned char *>(dst->data)+start*dst->nb[2],
                                    0, ggml_nbytes(g->y));
            start += n; // graph completed, leases can safely be released
        }
    }

    // Only sampled after a demand-only step, when every copy fence has completed.
    void accumulate(Traffic &t) const {
        t.access += stats.distinct * bytes;
        t.device += stats.demand * bytes;
        t.file += io.file_bytes;
        t.wait_us += stats.wait_us;
        t.read_us += io.read_us;
    }

    Json finish() {
        auto begin = Clock::now();
        cache.drain();
        const double drain = std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        Json result = {{"calls",stats.calls},{"tiles",stats.tiles},{"distinct",stats.distinct},
                {"demand",stats.demand},{"issued",stats.issued},{"slot_wait_us",stats.wait_us},
                {"prefetch_ready",stats.ready},{"prefetch_pending",stats.pending},
                {"prefetch_first_ready",stats.first_ready},{"prefetch_first_pending",stats.first_pending},
                {"prefetch_unused",stats.issued-stats.ready-stats.pending},
                {"drain_us",drain},{"weight_bytes",(stats.demand+stats.issued)*bytes},
                {"bytes_per_expert",bytes},{"weight_cache_bytes",bytes*cache.capacity()}};
        result["phases"] = {{"draft",stats.draft},{"verify",stats.verify},
                            {"replay",stats.replay},{"ar",stats.ar}};
        result["phase_loads"] = {{"draft",stats.draft_loads},{"verify",stats.verify_loads},
                                 {"replay",stats.replay_loads},{"ar",stats.ar_loads}};
        result["draft_routes"] = stats.draft_routes;
        result["target_routes"] = stats.target_routes;
        if (transfer->file) {
            result["dram_hits"] = io.dram_hits;
            result["file_experts"] = io.file_experts;
            result["file_reads"] = io.file_reads;
            result["file_bytes"] = io.file_bytes;
            result["read_us"] = io.read_us;
        }
        return result;
    }
};

inline std::string down_name(int layer) {
    return "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
}

// Read only GGUF metadata. Use GGML's actual quantized row strides.
inline void print_layout(const char *path) {
    ggml_context *raw = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path, {true, &raw}), gguf_free);
    require(file && raw, "cannot read GGUF tensor metadata");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(raw, ggml_free);
    Json sizes = Json::object();
    for (int il = 0; il < 40; ++il) {
        auto *w = ggml_get_tensor(ctx.get(), down_name(il).c_str());
        if (!w || w->ne[2] != 256 || w->ne[3] != 1) continue;
        const auto id = gguf_find_tensor(file.get(), down_name(il).c_str());
        require(id >= 0 && gguf_get_tensor_size(file.get(), id) == 256*w->nb[2],
                "unexpected expert tensor size");
        const auto offset = gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), id);
        sizes[std::to_string(il)] = {{"bytes_per_expert", w->nb[2]}, {"offset", offset}};
    }
    std::puts(sizes.dump().c_str());
}

struct Layer {
    int id;
    int slots;
    size_t bytes;
    std::uint64_t offset;
    Json ranking;
    std::unique_ptr<Projection> projection;
};

inline ChunkProfile read_chunk_profile(const Json &cfg) {
    ChunkProfile profile;
    profile.width = cfg.at("width").get<int>();
    const auto &prior = cfg.at("prior");
    require(profile.width >= 2 && profile.width <= 32 && prior.size() == size_t(profile.width),
            "invalid verifier width");
    for (int n = 0; n < profile.width; ++n)
        profile.prior[n] = prior.at(n).get<double>();
    for (const auto &row : cfg.at("candidates")) {
        ChunkCost c;
        c.chunk = row.at("chunk").get<int>();
        require(c.chunk >= 0 && c.chunk < profile.width, "invalid verifier chunk");
        c.gpu_miss = row.at("gpu_miss").get<double>();
        c.host_miss = row.at("host_miss").get<double>();
        c.copy_us_per_byte = row.at("copy_us_per_byte").get<double>();
        c.read_us_per_byte = row.at("read_us_per_byte").get<double>();
        for (int n = 0; n < profile.width; ++n) {
            c.core_us[n] = row.at("core_us").at(n).get<double>();
            c.access_bytes[n] = row.at("access_bytes").at(n).get<double>();
        }
        profile.candidates.push_back(c);
    }
    require(profile.candidates.size() >= 2, "need multiple verifier candidates");
    return profile;
}

class Session {
    inline static Session *active = nullptr;
    std::map<std::string, Layer, std::less<>> layers;
    ggml_backend_t gpu = nullptr;
    std::shared_ptr<Transfer> lane;
    int budget = 0;
    const BlockState *control = nullptr;
    bool multi = false;

    struct Sample {
        int width, chunk;
        double elapsed_us;
        Traffic traffic;
    };
    bool measuring = false;
    std::vector<OffloadCost> costs;
    OffloadFeedback feedback;
    ChunkProfile chunks;
    ChunkFeedback history;
    std::vector<Sample> samples;
    Traffic previous;
    Clock::time_point start;

    // All CPU workers take the same branch. Only the leader accesses mutable state.
    static int hook(int ith, ggml_tensor *dst) noexcept {
        auto &s = *active;
        if (!s.control) return 0;
        auto *w = dst->src[0];
        auto it = s.layers.find(w->name);
        if (it == s.layers.end()) return 0;
        if (ith != 0) return 1;
        auto &layer = it->second;
        try {
            if (!layer.projection) {
                require(ggml_is_contiguous(w) && w->ne[2] == 256 && w->ne[3] == 1 &&
                        w->buffer && ggml_backend_buffer_is_host(w->buffer),
                        "expected plain CPU expert weights");
                require(!s.multi || w->nb[2] == layer.bytes, "GGUF expert stride mismatch");
                layer.projection = std::make_unique<Projection>(
                    s.gpu, w, layer.id, layer.slots, s.lane, layer.offset);
            }
            auto &stats = layer.projection->stats;
            const Phase phase = s.control->phase();
            const auto *table = phase == Phase::Draft && s.budget ? &layer.ranking : nullptr;
            const auto before = stats.demand;
            layer.projection->run(dst, table, s.budget, s.control->projection_k());
            const auto loads = stats.demand - before;
            const auto routes = ggml_nelements(dst->src[2]);
            if (phase == Phase::Draft) stats.draft_routes += routes;
            else stats.target_routes += routes;
            switch (phase) {
                case Phase::Draft:  ++stats.draft;  stats.draft_loads += loads;  break;
                case Phase::Verify: ++stats.verify; stats.verify_loads += loads; break;
                case Phase::Replay: ++stats.replay; stats.replay_loads += loads; break;
                case Phase::AR:     ++stats.ar;     stats.ar_loads += loads;     break;
                default: throw std::logic_error("projection outside a decode phase");
            }
            return 1;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "Clover layer %d failed: %s\n", layer.id, e.what());
            std::abort();
        }
    }

public:
    Session() {
        const char *config = std::getenv("CLOVER_STAGE_CONFIG");
        if (!config) return;
        std::ifstream in(config);
        Json cfg = Json::parse(in);
        budget = cfg.at("budget").get<int>();
        multi = cfg.contains("layers");
        measuring = cfg.value("measure_rounds", false);
        if (measuring) {
            require(cfg.contains("file") && budget == 0, "round study needs demand-only file staging");
            if (cfg.contains("chunk_profile")) {
                require(!cfg.contains("width_profile"), "calibrate one policy at a time");
                chunks = read_chunk_profile(cfg.at("chunk_profile"));
            } else if (cfg.contains("width_profile")) {
                for (const auto &c : cfg.at("width_profile")) {
                    costs.push_back({c.at("width").get<int>(), c.at("continuation").get<double>(),
                        c.at("core_us").get<double>(), c.at("access_bytes").get<double>(),
                        c.at("gpu_miss").get<double>(), c.at("host_miss").get<double>(),
                        c.at("copy_us_per_byte").get<double>(), c.at("read_us_per_byte").get<double>()});
                }
                require(!costs.empty(), "empty adaptive profile");
            }
        }
        size_t remaining = multi ? cfg.at("cache_bytes").get<size_t>() : 0;
        size_t largest = 0;
        auto add = [&](const Json &row) {
            int il = row.at("layer").get<int>();
            int slots = row.at("slots").get<int>();
            size_t bytes = multi ? row.at("bytes_per_expert").get<size_t>() : 0;
            require(il >= 0 && il < 40 && slots >= 8 && slots <= 256 && budget >= 0 &&
                    budget <= slots, "bad staging configuration");
            if (multi) {
                require(bytes && bytes <= remaining / slots, "expert cache budget exceeded");
                remaining -= slots * bytes;
                largest = std::max(largest, bytes);
            }
            const auto offset = cfg.contains("file") ? row.at("offset").get<std::uint64_t>() : 0;
            Layer layer{il, slots, bytes, offset, budget ? row.at("ranking") : Json{}, nullptr};
            require(layers.emplace(down_name(il), std::move(layer)).second, "duplicate layer");
        };
        if (multi) {
            for (const auto &row : cfg.at("layers")) add(row);
        } else {
            add(cfg);
        }
        require(!layers.empty(), "empty layer selection");
        cuda_check(cudaSetDevice(0));
        if (multi) lane = std::make_shared<Transfer>(largest);
        if (cfg.contains("file")) {
            require(multi, "file cache needs a GGUF layout");
            lane->file = std::make_unique<FileCache>(cfg.at("file").get<std::string>(),
                cfg.at("dram_bytes").get<size_t>(), cfg.at("read_bytes").get<size_t>());
        }
        gpu = ggml_backend_init_by_name("CUDA0", nullptr);
        require(gpu != nullptr, "CUDA0 unavailable");
        active = this;
        clover_set_stage(hook);
    }
    ~Session() {
        if (gpu) {
            clover_set_stage(nullptr);
            active = nullptr;
            layers.clear();
            lane.reset();
            ggml_backend_free(gpu);
        }
    }

    static void begin_request() {
        if (!active) return;
        for (auto &[_, layer] : active->layers)
            if (layer.projection) layer.projection->reset();
        if (active->lane && active->lane->file) active->lane->file->reset();
        active->feedback = {};
        active->history = {};
        active->samples.clear();
        active->previous = {};
    }
    static void begin_round(const BlockState &control) {
        if (active) active->control = &control;
    }
    static int step_width(int maximum, int remaining, BlockState &control) {
        if (!active || !active->measuring) return maximum;
        auto &s = *active;
        if (s.chunks.width) {
            require(maximum == s.chunks.width, "verifier calibration width mismatch");
            control.select_chunk(s.history.choose(s.chunks));
        }
        const int width = s.costs.empty() ? maximum : s.feedback.choose(s.costs, maximum, remaining);
        s.start = Clock::now();
        return width;
    }

    static void end_step(int width, int accepted) {
        if (!active || !active->measuring) return;
        auto &s = *active;
        const double elapsed = std::chrono::duration<double,std::micro>(Clock::now()-s.start).count();
        Traffic total;
        for (const auto &[_, layer] : s.layers)
            if (layer.projection) layer.projection->accumulate(total);
        const Traffic step = total - s.previous;
        s.previous = total;
        s.samples.push_back({width, s.control->chunk(), elapsed, step});
        if (s.chunks.width) s.history.observe(accepted, step);
        else s.feedback.observe(width, accepted, step);
    }

    static Json round_log() {
        if (!active || !active->measuring) return nullptr;
        Json rows = Json::array();
        for (const auto &sample : active->samples) {
            const auto &t = sample.traffic;
            rows.push_back({{"width", sample.width}, {"chunk", sample.chunk}, {"elapsed_us", sample.elapsed_us},
                {"access_bytes", t.access}, {"device_bytes", t.device}, {"file_bytes", t.file},
                {"wait_us", t.wait_us}, {"read_us", t.read_us}});
        }
        return rows;
    }

    static Json finish_request() {
        if (!active) return nullptr;
        active->control = nullptr;
        Json stats = Json::object();
        for (auto &[_, layer] : active->layers) {
            if (!layer.projection) continue;
            if (!active->multi) return layer.projection->finish();
            stats[std::to_string(layer.id)] = layer.projection->finish();
        }
        return stats.empty() ? Json(nullptr) : stats;
    }
};

} // namespace stage
} // namespace clover
