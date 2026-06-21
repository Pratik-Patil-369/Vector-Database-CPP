// Text sliding-window chunker

#pragma once
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>

inline std::vector<std::string> chunk_text(const std::string& text, size_t chunk_size = 200, size_t overlap = 30) {
    std::vector<std::string> words;
    std::string word;
    std::stringstream ss(text);
    while (ss >> word) {
        words.push_back(word);
    }

    std::vector<std::string> chunks;
    if (words.size() <= chunk_size) {
        chunks.push_back(text);
        return chunks;
    }

    for (size_t i = 0; i < words.size(); i += (chunk_size - overlap)) {
        size_t end = std::min(i + chunk_size, words.size());
        std::string chunk = "";
        for (size_t j = i; j < end; ++j) {
            chunk += words[j] + " ";
        }
        chunks.push_back(chunk);
        if (end == words.size()) break; // Terminate when end of vector is reached
    }
    return chunks;
}