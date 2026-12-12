// Single-sequence CPU cache experiment for the speculative-self runner.
#include "llama-memory-hybrid.h"
#include "kv_window.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

static void clover_hint_lines(const void *base, size_t bytes) {
    const auto *data = static_cast<const char *>(base);
    for (size_t offset = 0; offset < bytes; offset += 64) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(data + offset, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(data + offset, _MM_HINT_T0);
#else
        throw std::runtime_error("CPU prefetch unavailable on this compiler");
#endif
    }
}

size_t llama_kv_cache::clover_visit(int prefix, bool hint) const {
    if (v_trans || n_stream != 1 || layers.empty())
        throw std::runtime_error("KV experiment requires one stream and row-major V (enable flash attention)");
    const auto *k = layers.front().k;
    const auto *v = layers.front().v;
    auto host_rows = [](const ggml_tensor *t) {
        return t && t->buffer && t->data && ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t);
    };
    if (!host_rows(k) || !host_rows(v))
        throw std::runtime_error("KV experiment requires contiguous host K and V (disable KV offload)");
    const size_t pair_bytes = k->nb[1] + v->nb[1];
    const size_t rows = clover::prefix_rows(v_cells.front(), prefix, pair_bytes);
    if (hint) {
        clover_hint_lines(k->data, rows * k->nb[1]);
        clover_hint_lines(v->data, rows * v->nb[1]);
    }
    return rows * pair_bytes;
}

size_t clover::visit_kv(llama_context *ctx, int prefix, bool hint) {
    auto *memory = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    if (!memory) throw std::runtime_error("KV experiment expects Clover hybrid memory");
    return memory->get_mem_attn()->clover_visit(prefix, hint);
}
