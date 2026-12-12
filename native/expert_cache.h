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

struct Copy {
    Expert key;
    std::size_t slot;
};
using Copies = std::vector<Copy>;

class ExpertCache {
public:
    using Loader = std::function<void(Expert, std::size_t)>;

    using BatchLoader = std::function<void(const Copies &)>;

    ExpertCache(std::size_t capacity, Loader loader,
                std::shared_ptr<CopyQueue> worker = std::make_shared<CopyQueue>())
        : ExpertCache(capacity, [fn = std::move(loader)](const Copies &copies) {
              for (const auto &item : copies) fn(item.key, item.slot);
          }, std::move(worker)) {}

    ExpertCache(std::size_t capacity, BatchLoader loader,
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

    // A previous round's unclaimed copy may still be resident.
    enum class Claim { None, Earlier, Latest };
    Claim claim_prefetch(const Lease &slot) {
        const auto issued = std::exchange(speculative[slot->index], 0);
        if (!issued) return Claim::None;
        return issued == wave ? Claim::Latest : Claim::Earlier;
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
        if (!fill({key}, false)) return {};
        return slots.back();
    }

    // Call after pinning all hits. The absent keys must be unique.
    void demand(const std::vector<Expert> &missing) {
        if (missing.empty()) return;
        const auto available = limit - slots.size() + std::count_if(
            slots.begin(), slots.end(), [](const Lease &s) {
                return s.use_count() == 1 && s->complete();
            });
        if (available < missing.size()) drain();
        if (fill(missing, false) != missing.size())
            throw std::logic_error("batch exceeds available cache slots");
    }

    std::size_t prefetch(const std::vector<Expert> &ranked, std::size_t budget) {
        ++wave; // Even an empty prediction closes the previous round.
        std::vector<Expert> selected;
        for (auto key : ranked) {
            if (selected.size() == budget) break;
            if (!resident(key) && std::find(selected.begin(), selected.end(), key) == selected.end())
                selected.push_back(key);
        }
        return fill(selected, true);
    }

private:
    // One queue job and one fence per batch. Never overwrite a leased or unfinished slot.
    std::size_t fill(const std::vector<Expert> &keys, bool prediction) {
        if (keys.empty()) return 0;
        Copies copies;
        copies.reserve(keys.size());
        for (auto key : keys) {
            if (slots.size() + copies.size() >= limit) {
                auto victim = std::find_if(slots.begin(), slots.end(), [](const Lease &s) {
                    return s.use_count() == 1 && s->complete();
                });
                if (victim == slots.end()) break;
                copies.push_back({key, (*victim)->wait()});
                slots.erase(victim);
            } else {
                copies.push_back({key, slots.size() + copies.size()});
            }
        }
        if (copies.empty()) return 0;
        auto ready = queue->submit([this, copies] { load(copies); });
        for (const auto &copy : copies) {
            speculative[copy.slot] = prediction ? wave : 0;
            slots.push_back(std::make_shared<Slot>(Slot{copy.key, copy.slot, ready}));
        }
        return copies.size();
    }

    std::size_t limit;
    BatchLoader load;
    std::vector<std::size_t> speculative;
    std::size_t wave = 0;
    std::vector<Lease> slots; // LRU at front. Small, fixed-size per-layer working sets.
    std::shared_ptr<CopyQueue> queue;
};
} // namespace clover
