// KD-Tree index for low-D demo points

#pragma once
#include "types.hpp"
#include "metrics.hpp"
#include <queue>
#include <cmath>
#include <algorithm>

struct KDNode {
    VectorItem item;
    int axis;
    KDNode* left = nullptr;
    KDNode* right = nullptr;
    KDNode(VectorItem it, int ax) : item(it), axis(ax) {}
};

class KDTree {
private:
    KDNode* root = nullptr;

    KDNode* insert_recursive(KDNode* node, const VectorItem& item, int depth) {
        if (node == nullptr) {
            int k = item.embedding.size();
            return new KDNode(item, depth % k); // Cycle through dimensions [3.4]
        }

        int axis = node->axis;
        if (item.embedding[axis] < node->item.embedding[axis]) {
            node->left = insert_recursive(node->left, item, depth + 1);
        } else {
            node->right = insert_recursive(node->right, item, depth + 1);
        }
        return node;
    }

    void search_recursive(KDNode* node, const std::vector<float>& query, size_t k,std::priority_queue<std::pair<float, KDNode*>>& pq) {
        if (node == nullptr) return;

        float dist = euclidean_distance(query, node->item.embedding);
        pq.push({dist, node});
        if (pq.size() > k) {
            pq.pop();
        }

        int axis = node->axis;
        float diff = query[axis] - node->item.embedding[axis];

        KDNode* next_branch = (diff < 0) ? node->left : node->right;
        KDNode* other_branch = (diff < 0) ? node->right : node->left;

        search_recursive(next_branch, query, k, pq);

        // Hyper-slab pruning check [3.4]
        if (pq.size() < k || std::abs(diff) < pq.top().first) {
            search_recursive(other_branch, query, k, pq);
        }
    }

    void traverse(KDNode* node, std::vector<VectorItem>& items) const {
        if (node == nullptr) return;
        items.push_back(node->item);
        traverse(node->left, items);
        traverse(node->right, items);
    }

public:
    std::vector<VectorItem> get_all_items() const {
        std::vector<VectorItem> items;
        traverse(root, items);
        return items;
    }

    void insert(const VectorItem& item) {
        root = insert_recursive(root, item, 0);
    }

    std::vector<SearchResult> search(const std::vector<float>& query, size_t k) {
        std::priority_queue<std::pair<float, KDNode*>> pq;
        search_recursive(root, query, k, pq);

        std::vector<SearchResult> results;
        while (!pq.empty()) {
            auto [dist, node] = pq.top();
            pq.pop();
            results.push_back({node->item.id, dist, node->item.text, node->item.category});
        }
        std::reverse(results.begin(), results.end());
        return results;
    }
};