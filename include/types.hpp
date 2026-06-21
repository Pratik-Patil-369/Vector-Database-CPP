// Common struct definitions

#pragma once
#include <vector>
#include <string>

struct VectorItem {
    int id;
    std::vector<float> embedding;
    std::string text;
    std::string category; // Document title or category name
};

struct SearchResult {
    int id;
    float distance;
    std::string text;
    std::string category;
};