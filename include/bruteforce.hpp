// Exact STL search (ground-truth baseline)

#pragma once
#include "types.hpp"
#include "metrics.hpp"
#include <queue>
#include <algorithm>

class BruteForceDB {
private:
    std::vector<VectorItem> items;
public:
    void insert(const VectorItem& item) {
        items.push_back(item);
    }

    std::vector<VectorItem> get_all_items() const {
        return items;
    }

    std::vector<SearchResult> search(const std::vector<float>& query, size_t k, const std::string& metric) {
        if (items.empty()) return {};

        auto dist_fn = euclidean_distance;
        if (metric == "cosine") dist_fn = cosine_distance;
        else if (metric == "manhattan") dist_fn = manhattan_distance;

        // Max-heap stores pairs of {distance, item_index} [3.3]
        std::priority_queue<std::pair<float, size_t>> pq;

        for (size_t i = 0; i < items.size(); ++i) {
            float dist = dist_fn(query, items[i].embedding);
            pq.push({dist, i});
            if (pq.size() > k) {
                pq.pop(); // Keep only the k-nearest matches [3.3]
            }
        }

        std::vector<SearchResult> results;
        while (!pq.empty()) {
            auto [dist, idx] = pq.top();
            pq.pop();
            results.push_back({items[idx].id, dist, items[idx].text, items[idx].category});
        }
        std::reverse(results.begin(), results.end());
        return results;
    }
};