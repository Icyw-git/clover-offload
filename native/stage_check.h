#pragma once

#include "ggml_stage.h"
#include <sstream>

namespace clover::stage {

// Small integer inputs keep both the reference and the GPU products exact.
// No model, tokenizer or trace is needed. This tests Projection, not CPU dispatch.
inline void self_test() {
    cuda_check(cudaSetDevice(0));
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(
        ggml_backend_init_by_name("CUDA0", nullptr), ggml_backend_free);
    require(gpu != nullptr, "CUDA0 unavailable");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16*1024*1024, nullptr, false}), ggml_free);
    require(ctx != nullptr, "cannot allocate test tensors");

    constexpr int dim = 128, rows = 32, k = 8, tokens = 3;
    auto *w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, rows, 256);
    auto *x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, k, tokens);
    auto *ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, k, tokens);
    auto *y = ggml_mul_mat_id(ctx.get(), w, x, ids);
    auto *weights = static_cast<float *>(w->data);
    auto *input = static_cast<float *>(x->data);
    auto *routes = static_cast<int32_t *>(ids->data);
    auto *output = static_cast<float *>(y->data);
    for (int i = 0; i < dim*rows*256; ++i) weights[i] = (i*3 % 19) - 9;
    for (int i = 0; i < dim*k*tokens; ++i) input[i] = (i % 7) - 3;
    for (int i = 0; i < k*tokens; ++i) routes[i] = (i/k == 1 ? 128 : 24) + (i*5 % k);

    auto check = [&](const float *matrix, const float *result, int count = 8) {
        for (int i = 0; i < count*tokens; ++i) {
            for (int r = 0; r < rows; ++r) {
                float expected = 0;
                for (int j = 0; j < dim; ++j)
                    expected += input[i*dim+j] * matrix[(routes[i]*rows+r)*dim+j];
                require(result[i*rows+r] == expected, "routed GPU result differs from host dot product");
            }
        }
    };
    {
        // Both graphs use three rows. Alternating K must not reuse the wrong shape.
        Projection p(gpu.get(), w, 0, 16);
        auto *small_x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, 4, tokens);
        auto *small_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, tokens);
        std::copy_n(input, dim*4*tokens, static_cast<float *>(small_x->data));
        std::copy_n(routes, 4*tokens, static_cast<int32_t *>(small_ids->data));
        auto *small_y = ggml_mul_mat_id(ctx.get(), w, small_x, small_ids);
        p.run(small_y, nullptr, 0, 4);
        check(weights, static_cast<float *>(small_y->data), 4);
        p.run(y, nullptr, 0);
        check(weights, output);
        p.run(small_y, nullptr, 0, 4);
        check(weights, static_cast<float *>(small_y->data), 4);
        require(p.stats.tiles == 3 && p.stats.demand == 16, "mixed top-k cache reuse");
    }
    {
        Projection p(gpu.get(), w, 0, k);
        p.run(y, nullptr, 0);
        check(weights, output);
        require(p.stats.tiles == 3 && p.stats.demand == 24, "unexpected eviction count");
    }
    {
        auto lane = std::make_shared<Transfer>(w->nb[2]);
        Projection p(gpu.get(), w, 0, 18, lane);
        auto *w2 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, rows, 256);
        auto *matrix = static_cast<float *>(w2->data);
        for (int i = 0; i < dim*rows*256; ++i) matrix[i] = -weights[i];
        auto *y2 = ggml_mul_mat_id(ctx.get(), w2, x, ids);
        Projection other(gpu.get(), w2, 1, 16, lane);
        Json ranking = {{"default", {180, 181}}};
        p.run(y, &ranking, 2);
        check(weights, output);
        require(p.stats.issued == 2 && p.stats.demand == 16, "missing speculative copies");
        other.run(y2, nullptr, 0);
        check(matrix, static_cast<float *>(y2->data));
        require(other.stats.demand == 16, "layers shared cached weights");
        routes[0] = 180;
        routes[1] = 181;
        std::fill_n(output, rows*k*tokens, 0.0f);
        p.run(y, nullptr, 0);
        check(weights, output);
        require(p.stats.demand == 16 && p.stats.ready + p.stats.pending == 2,
                "failed to reuse prefetched weights");
        require(p.stats.first_ready + p.stats.first_pending == 2, "first tile accounting");
    }
    {
        // Force device eviction and reuse the first eight host entries.
        auto lane = std::make_shared<Transfer>(w->nb[2]);
        std::string blob = "prefix";
        blob.append(reinterpret_cast<const char *>(weights), ggml_nbytes(w));
        lane->file = std::make_unique<FileCache>(
            std::make_unique<std::istringstream>(blob), 16*w->nb[2], 4*w->nb[2]);
        Projection p(gpu.get(), w, 0, 8, lane, 6);
        routes[0] = 24;
        routes[1] = 29;
        p.run(y, nullptr, 0);
        check(weights, output);
        const auto stats = p.finish();
        require(stats.at("file_reads") == 4 && stats.at("dram_hits") == 8,
                "file staging did not reuse the host cache");
    }
    std::puts("Clover CUDA projection check passed (FP32, isolation, prefetch and file staging)");
}

} // namespace clover::stage
