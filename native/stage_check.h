#pragma once

#include "ggml_stage.h"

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

    auto check = [&] {
        for (int i = 0; i < k*tokens; ++i) {
            for (int r = 0; r < rows; ++r) {
                float expected = 0;
                for (int j = 0; j < dim; ++j)
                    expected += input[i*dim+j] * weights[(routes[i]*rows+r)*dim+j];
                require(output[i*rows+r] == expected, "routed GPU result differs from host dot product");
            }
        }
    };
    {
        Projection p(gpu.get(), w, 0, k);
        p.run(y, nullptr, 0);
        check();
        require(p.stats.tiles == 3 && p.stats.demand == 24, "unexpected eviction count");
    }
    {
        Projection p(gpu.get(), w, 0, 18);
        Json ranking = {{"default", {180, 181}}};
        p.run(y, &ranking, 2);
        check();
        require(p.stats.issued == 2 && p.stats.demand == 16, "missing speculative copies");
        routes[0] = 180;
        routes[1] = 181;
        std::fill_n(output, rows*k*tokens, 0.0f);
        p.run(y, nullptr, 0);
        check();
        require(p.stats.demand == 16 && p.stats.ready + p.stats.pending == 2,
                "failed to reuse prefetched weights");
    }
    std::puts("Clover CUDA projection check passed (FP32, eviction and prefetch reuse)");
}

} // namespace clover::stage
