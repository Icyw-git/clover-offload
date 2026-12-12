// Optional, synchronous diagnostic hook for dllm.cpp's single-sequence runner.
// Collect the final routed IDs used by the down projection, not coreset candidates.
#pragma once

#include "ggml-backend.h"
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

class route_trace {
    std::ofstream out;
    bool recording = false;
    int request = -1;
    int round = 0;
    std::vector<uint8_t> buffer;

    static bool observe(ggml_tensor * op, bool ask, void * data) {
        auto & self = *static_cast<route_trace *>(data);
        if (!self.recording || op->op != GGML_OP_MUL_MAT_ID) {
            return !ask;
        }
        const char * weight = std::strstr(op->src[0]->name, "blk.");
        int layer = 0;
        if (!weight || !std::strstr(weight, ".ffn_down_exps.") ||
            std::sscanf(weight, "blk.%d.", &layer) != 1) {
            return !ask;
        }
        if (!ask) {
            self.write_ids(layer, op->src[2]);
        }
        return true;
    }

    void write_ids(int layer, const ggml_tensor * ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
        buffer.resize(ggml_nbytes(ids));
        ggml_backend_tensor_get(ids, buffer.data(), 0, buffer.size());
        out << '[' << layer << ",[";
        for (int64_t t = 0; t < ids->ne[1]; ++t) {
            if (t) { out << ','; }
            out << '[';
            for (int64_t k = 0; k < ids->ne[0]; ++k) {
                int32_t id;
                std::memcpy(&id, buffer.data() + t * ids->nb[1] + k * ids->nb[0], sizeof(id));
                if (k) { out << ','; }
                out << id;
            }
            out << ']';
        }
        out << "]]\n";
    }

public:
    void install(common_params & params) {
        if (const char * path = std::getenv("CLOVER_TRACE")) {
            out.open(path);
            if (!out) { throw std::runtime_error("cannot create CLOVER_TRACE"); }
            params.cb_eval = observe;
            params.cb_eval_user_data = this;
        }
    }

    void next_request() {
        ++request;
        round = 0;
    }

    void begin() {
        if (!out.is_open()) { return; }
        out << "{\"request\":" << request << ",\"round\":" << round++ << "}\n";
        recording = true;
    }

    void end() { recording = false; }
};
