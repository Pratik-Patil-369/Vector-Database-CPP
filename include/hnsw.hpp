// HNSW index for high-D RAG chunks

#pragma once
#include "types.hpp"
#include "metrics.hpp"
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <queue>
#include <cmath>
#include <algorithm>

struct HNSWNode {
    VectorItem item;
    int max_level;
    // neighbors[level][index] points to neighbor node IDs [3.5]
    std::vector<std::vector<int>> neighbors; 
};

class HNSWIndex {
private:
    std::unordered_map<int, HNSWNode> nodes;
    int entry_point_id = -1;
    int max_level = -1;

    // Standard Hyperparameters [3.5]
    const int M = 16;                 // Max links per node [3.5]
    const int M0 = 32;                // Max links for Layer 0 [3.5]
    const int ef_construction = 200;  // Exploration depth during insertion [3.5]
    const int ef_search = 50;         // Exploration depth during search [3.5]
    const float mL = 1.0f / std::log(float(M));

    std::default_random_engine rng{1337};

    int generate_random_level() {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        if (r == 0.0f) r = 0.00001f; // Prevent evaluation of log(0)
        return static_cast<int>(-std::log(r) * mL);
    }

    int search_layer_greedy(const std::vector<float>& query, int start_node_id, int level) {
        int curr_id = start_node_id;
        float curr_dist = euclidean_distance(query, nodes[curr_id].item.embedding);
        bool changed = true;

        while (changed) {
            changed = false;
            for (int neighbor_id : nodes[curr_id].neighbors[level]) {
                float d = euclidean_distance(query, nodes[neighbor_id].item.embedding);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr_id = neighbor_id;
                    changed = true;
                }
            }
        }
        return curr_id;
    }

    std::priority_queue<std::pair<float, int>> search_layer(
        const std::vector<float>& query, 
        const std::vector<int>& enter_points, 
        int ef, 
        int level
    ) {
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>>> v;
        std::priority_queue<std::pair<float, int>> C;
        std::unordered_set<int> visited;

        for (int ep : enter_points) {
            float dist = euclidean_distance(query, nodes[ep].item.embedding);
            visited.insert(ep);
            v.push({dist, ep});
            C.push({dist, ep});
        }

        while (!v.empty()) {
            auto [curr_dist, curr_id] = v.top();
            v.pop();

            if (curr_dist > C.top().first) {
                break;
            }

            for (int neighbor_id : nodes[curr_id].neighbors[level]) {
                if (visited.find(neighbor_id) == visited.end()) {
                    visited.insert(neighbor_id);
                    float d = euclidean_distance(query, nodes[neighbor_id].item.embedding);

                    if (d < C.top().first || C.size() < static_cast<size_t>(ef)) {
                        v.push({d, neighbor_id});
                        C.push({d, neighbor_id});
                        if (C.size() > static_cast<size_t>(ef)) {
                            C.pop();
                        }
                    }
                }
            }
        }
        return C;
    }

public:
    void insert(const VectorItem& item) {
        int new_id = item.id;
        int insert_level = generate_random_level();

        HNSWNode new_node;
        new_node.item = item;
        new_node.max_level = insert_level;
        new_node.neighbors.resize(insert_level + 1);
        nodes[new_id] = new_node;

        if (entry_point_id == -1) {
            entry_point_id = new_id;
            max_level = insert_level;
            return;
        }

        int curr_ep = entry_point_id;
        // Search top down using greedy search to find entry point [3.5]
        for (int l = max_level; l > insert_level; --l) {
            curr_ep = search_layer_greedy(item.embedding, curr_ep, l);
        }

        std::vector<int> enter_points = {curr_ep};
        for (int l = std::min(max_level, insert_level); l >= 0; --l) {
            auto candidates = search_layer(item.embedding, enter_points, ef_construction, l);
            std::vector<int> nearest;
            while (!candidates.empty()) {
                nearest.push_back(candidates.top().second);
                candidates.pop();
            }

            int limit = (l == 0) ? M0 : M;
            for (int neighbor : nearest) {
                if (neighbor == new_id) continue;
                nodes[new_id].neighbors[l].push_back(neighbor);
                nodes[neighbor].neighbors[l].push_back(new_id);

                // Simple link heuristic: Drop the furthest neighbor if connection limit is exceeded [3.5]
                if (nodes[neighbor].neighbors[l].size() > static_cast<size_t>(limit)) {
                    std::vector<std::pair<float, int>> dists;
                    for (int n : nodes[neighbor].neighbors[l]) {
                        dists.push_back({euclidean_distance(nodes[neighbor].item.embedding, nodes[n].item.embedding), n});
                    }
                    std::sort(dists.begin(), dists.end());
                    nodes[neighbor].neighbors[l].clear();
                    for (size_t idx = 0; idx < static_cast<size_t>(limit); ++idx) {
                        nodes[neighbor].neighbors[l].push_back(dists[idx].second);
                    }
                }
            }
            enter_points = nearest;
        }

        if (insert_level > max_level) {
            max_level = insert_level;
            entry_point_id = new_id;
        }
    }

    std::vector<VectorItem> get_all_items() const {
        std::vector<VectorItem> items;
        for (const auto& [id, node] : nodes) {
            items.push_back(node.item);
        }
        return items;
    }

    std::vector<SearchResult> search(const std::vector<float>& query, size_t k) {
        if (entry_point_id == -1) return {};

        int curr_ep = entry_point_id;
        for (int l = max_level; l > 0; --l) {
            curr_ep = search_layer_greedy(query, curr_ep, l);
        }

        auto candidates = search_layer(query, {curr_ep}, std::max(static_cast<int>(k), ef_search), 0);
        std::vector<SearchResult> results;

        while (!candidates.empty()) {
            int id = candidates.top().second;
            float dist = candidates.top().first;
            candidates.pop();
            results.push_back({id, dist, nodes[id].item.text, nodes[id].item.category});
        }
        std::reverse(results.begin(), results.end());
        if (results.size() > k) results.resize(k);
        return results;
    }
};