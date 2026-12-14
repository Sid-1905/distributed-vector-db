#pragma once
#include "distance.hpp"
#include "vector_storage.hpp"
#include <vector>
#include <queue>
#include <span>
#include <utility>
#include <cstdint>
#include <stdexcept>
#include <algorithm>

namespace vectordb {

struct SearchResult {
uint64_t id;
float distance;
};

class BruteForceIndex {
public:
    BruteForceIndex(std::size_t dim, Metric metric = Metric::L2)
        : metric_(metric), storage_(dim) {}

    void insert(uint64_t id, std::span<const float> vec) {
        storage_.insert(id, vec);    
    }

    std::vector<SearchResult> search(std::span<const float> query, std::size_t k) const {
        if (k == 0 || storage_.size() == 0) return {};

        using Pair = std::pair<float, uint64_t>;
        std::priority_queue<Pair> max_heap;

        for (std::size_t i = 0; i < storage_.size(); ++i) {
            std::span<const float> candidate = storage_.get_by_slot(i);
            float dist = (metric_ == Metric::L2)
                ? l2_distance_sq(query, candidate)
                : cosine_distance(query, candidate);

            uint64_t id = storage_.get_id(i);
            if (max_heap.size() < k) {
                max_heap.emplace(dist, id);
            } else if (dist < max_heap.top().first) {
                max_heap.pop();
                max_heap.emplace(dist, id);
            }
        }

        std::vector<SearchResult> results;
        results.reserve(max_heap.size());
        while (!max_heap.empty()) {
            results.push_back({max_heap.top().second, max_heap.top().first});
            max_heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    std::size_t size() const { return storage_.size(); }
    const VectorStorage& storage() const { return storage_; }

private:
    Metric metric_;
    VectorStorage storage_;
};

}