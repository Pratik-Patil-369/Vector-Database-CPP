// C++ Ollama HTTP client (Embed/Generate)

#pragma once
#include "../third_party/httplib.h"
#include "../third_party/json.hpp"
#include <vector>
#include <string>
#include <iostream>

using json = nlohmann::json;

class OllamaClient {
private:
    httplib::Client cli{"localhost", 11434};
public:
    OllamaClient() {
        cli.set_read_timeout(120); // Allow time for slow CPU processing
    }

    std::vector<float> get_embedding(const std::string& text) {
        json body = {
            {"model", "nomic-embed-text"},
            {"prompt", text}
        };

        auto res = cli.Post("/api/embeddings", body.dump(), "application/json");
        if (res && res->status == 200) {
            auto res_json = json::parse(res->body);
            return res_json.at("embedding").get<std::vector<float>>();
        }
        std::cerr << "[Ollama ERROR] Embedding generation failed." << std::endl;
        return {};
    }

    std::string generate_answer(const std::string& prompt) {
        json body = {
            {"model", "llama3.1:latest"},
            {"prompt", prompt},
            {"stream", false}
        };

        auto res = cli.Post("/api/generate", body.dump(), "application/json");
        if (res && res->status == 200) {
            auto res_json = json::parse(res->body);
            return res_json.at("response").get<std::string>();
        }
        return "[Ollama ERROR] Generation pipeline failed.";
    }
};