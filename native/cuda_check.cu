// Independent H2D smoke test. Never patches model weights.
#include "expert_cache.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

static void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main(int argc, char **argv) try {
    const std::size_t bytes = argc == 2 ? std::stoull(argv[1]) : 786432;
    if (!bytes) return 2;
    constexpr int rounds = 128;
    unsigned char *host = nullptr, *device = nullptr;
    cudaStream_t stream;
    checked(cudaSetDevice(0));
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    checked(cudaMallocHost(&host, 4 * bytes));
    checked(cudaMalloc(&device, 2 * bytes));
    for (int id=0; id<4; ++id) std::fill_n(host + bytes * id, bytes, id + 1);
    {
        clover::ExpertCache cache(2, [&](clover::Expert key, std::size_t slot) {
            checked(cudaSetDevice(0));
            checked(cudaMemcpyAsync(device + bytes * slot, host + bytes * key.id, bytes,
                                    cudaMemcpyHostToDevice, stream));
            checked(cudaStreamSynchronize(stream));
        });
        if (cache.prefetch({{0,0},{0,1}}, 2) != 2) throw std::runtime_error("prefetch refused");
        std::vector<unsigned char> copied(bytes);
        for (int i=0; i<8; ++i) {
            auto lease = cache.acquire({0,i%4});
            if (!lease) throw std::runtime_error("slot unavailable");
            checked(cudaMemcpy(copied.data(), device + bytes * lease->wait(), bytes,
                               cudaMemcpyDeviceToHost));
            if (!std::equal(copied.begin(), copied.end(), host + bytes * (i%4)))
                throw std::runtime_error("copied incorrect expert");
        }
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i=0; i<rounds; ++i)
        checked(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,stream));
    checked(cudaStreamSynchronize(stream));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout << "{\"expert_bytes\":" << bytes << ",\"effective_gbps\":"
              << rounds * double(bytes) / seconds / 1e9 << "}\n";
    checked(cudaFree(device));
    checked(cudaFreeHost(host));
    checked(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
