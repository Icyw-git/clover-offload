#pragma once

#include "expert_cache.h"
#include <cstdint>
#include <fstream>
#include <iterator>
#include <list>
#include <map>
#include <string>

namespace clover {

struct FileStats {
    std::size_t dram_hits = 0, file_experts = 0, file_reads = 0, file_bytes = 0;
    double read_us = 0;
};

// The shared copy worker owns the cursor, LRU and scratch buffer. Reset only after drain.
class FileCache {
    using Bytes = std::vector<char>;
    struct Entry {
        std::pair<int, int> key;
        Bytes data;
    };
    std::unique_ptr<std::istream> file;
    std::size_t capacity, max_read, used = 0;
    std::list<Entry> lru;
    std::map<std::pair<int, int>, std::list<Entry>::iterator> index;
    Bytes scratch;

    void retain(Expert key, const char *src, std::size_t bytes) {
        if (bytes > capacity) return;
        while (used + bytes > capacity) {
            const auto &old = lru.front();
            used -= old.data.size();
            index.erase(old.key);
            lru.pop_front();
        }
        lru.push_back({{key.layer, key.id}, Bytes(src, src + bytes)});
        index.emplace(lru.back().key, std::prev(lru.end()));
        used += bytes;
    }

public:
    FileCache(const std::string &path, std::size_t dram, std::size_t read_limit)
        : FileCache(std::make_unique<std::ifstream>(path, std::ios::binary), dram, read_limit) {}

    FileCache(std::unique_ptr<std::istream> input, std::size_t dram, std::size_t read_limit)
        : file(std::move(input)), capacity(dram), max_read(read_limit) {
        if (!*file) throw std::runtime_error("cannot open expert weight file");
    }

    void reset() {
        index.clear();
        lru.clear();
        used = 0;
    }

    std::size_t resident_bytes() const { return used; }

    // One layer, one contiguous expert tensor, distinct IDs. Consume each pointer
    // synchronously before any eviction or scratch reuse.
    template<class Sink>
    void fetch(const Copies &copies, std::uint64_t offset, std::size_t bytes,
               FileStats &stats, Sink sink) {
        Copies missing;
        for (const auto &item : copies) {
            auto hit = index.find({item.key.layer, item.key.id});
            if (hit == index.end()) {
                missing.push_back(item);
            } else {
                lru.splice(lru.end(), lru, hit->second);
                sink(item.slot, hit->second->data.data());
                ++stats.dram_hits;
            }
        }
        std::sort(missing.begin(), missing.end(), [](const Copy &a, const Copy &b) {
            return a.key.id < b.key.id;
        });
        const auto limit = std::max<std::size_t>(1, max_read / bytes);
        for (std::size_t start = 0; start < missing.size();) {
            auto end = start + 1;
            while (end < missing.size() && end - start < limit &&
                   missing[end].key.id == missing[end-1].key.id + 1) ++end;
            const auto n = (end - start) * bytes;
            scratch.resize(n);
            auto begin = std::chrono::steady_clock::now();
            file->seekg(static_cast<std::streamoff>(offset + bytes * missing[start].key.id));
            if (!file->read(scratch.data(), static_cast<std::streamsize>(n)))
                throw std::runtime_error("incomplete expert weight read");
            stats.read_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - begin).count();
            ++stats.file_reads;
            stats.file_bytes += n;
            stats.file_experts += end - start;
            for (auto j = start; j < end; ++j) {
                auto *src = scratch.data() + (j - start) * bytes;
                sink(missing[j].slot, src);
                retain(missing[j].key, src, bytes);
            }
            start = end;
        }
    }
};

} // namespace clover
