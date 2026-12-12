#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace clover {

struct Expert {
    int layer;
    int id;
    bool operator==(Expert other) const { return layer == other.layer && id == other.id; }
};

// One copy engine. The calling scheduler owns the cache. Only the worker invokes load().
// load(key, slot) must return after the slot is readable, and may throw.
class CopyQueue {
    using Job = std::packaged_task<void()>;
    std::deque<Job> jobs;
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::thread worker;

    void consume() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [this] { return stopping || !jobs.empty(); });
            if (jobs.empty()) return;
            Job job = std::move(jobs.front());
            jobs.pop_front();
            lock.unlock();
            job(); // Exceptions propagate through the associated future.
        }
    }

public:
    CopyQueue() : worker([this] { consume(); }) {}
    ~CopyQueue() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
    }

    std::shared_future<void> submit(std::function<void()> copy) {
        Job job(std::move(copy));
        auto ready = job.get_future().share();
        {
            std::lock_guard<std::mutex> lock(mutex);
            jobs.push_back(std::move(job));
        }
        wake.notify_one();
        return ready;
    }
};

struct Slot {
    Expert key;
    std::size_t index;
    std::shared_future<void> ready;
    bool complete() const {
        return ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }
    std::size_t wait() const {
        ready.get();
        return index;
    }
};

// Keep a lease until the last kernel using this slot has completed.
using Lease = std::shared_ptr<const Slot>;

class ExpertCache {
public:
    using Loader = std::function<void(Expert, std::size_t)>;

    ExpertCache(std::size_t capacity, Loader loader,
                std::shared_ptr<CopyQueue> worker = std::make_shared<CopyQueue>())
        : limit(capacity), load(std::move(loader)), speculative(capacity), queue(std::move(worker)) {
        if (!capacity) throw std::invalid_argument("cache requires at least one slot");
        slots.reserve(capacity);
    }

    ExpertCache(const ExpertCache &) = delete;
    ExpertCache &operator=(const ExpertCache &) = delete;
    ~ExpertCache() {
        // The copy lane may outlive this layer. Jobs capture this cache.
        for (const auto &slot : slots) slot->ready.wait();
    }

    std::size_t capacity() const { return limit; }

    Lease resident(Expert key) const {
        for (const auto &slot : slots)
            if (slot->key == key) return slot;
        return {};
    }

    // Only the scheduler touches this bit. Count the first demand per issued copy.
    bool claim_prefetch(const Lease &slot) {
        return std::exchange(speculative[slot->index], false);
    }

    void drain() const {
        for (const auto &slot : slots) slot->wait();
    }

    // Only called between requests after all projection leases have been released.
    void reset() {
        drain();
        slots.clear();
    }

    // Empty means all slots are leased or in flight. Callers can skip speculative work
    // or fall back to their normal demand path. Pending copies are never duplicated.
    Lease acquire(Expert key) {
        auto found = std::find_if(slots.begin(), slots.end(),
                                  [key](const Lease &s) { return s->key == key; });
        if (found != slots.end()) {
            std::rotate(found, found + 1, slots.end());
            return slots.back();
        }
        std::size_t index = slots.size();
        if (index == limit) {
            auto victim = std::find_if(slots.begin(), slots.end(), [](const Lease &s) {
                return s.use_count() == 1 && s->complete();
            });
            if (victim == slots.end()) return {};
            index = (*victim)->wait(); // propagate failed speculative transfers too
            slots.erase(victim);
        }
        speculative[index] = false;
        auto slot = std::make_shared<Slot>(Slot{key, index, {}});
        slot->ready = queue->submit([this, key, index] { load(key, index); });
        slots.push_back(std::move(slot));
        return slots.back();
    }

    // Inputs are already ranked. Only new transfers spend the budget.
    std::size_t prefetch(const std::vector<Expert> &ranked, std::size_t budget) {
        std::vector<Lease> issued;
        for (auto key : ranked) {
            if (issued.size() == budget) break;
            if (resident(key)) continue;
            auto lease = acquire(key);
            if (!lease) break;
            speculative[lease->index] = true;
            issued.push_back(std::move(lease));
        }
        return issued.size();
    }

private:
    std::size_t limit;
    Loader load;
    std::vector<unsigned char> speculative;
    std::vector<Lease> slots; // LRU at front. Small, fixed-size per-layer working sets.
    std::shared_ptr<CopyQueue> queue;
};
} // namespace clover
