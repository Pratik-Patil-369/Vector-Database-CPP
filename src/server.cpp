// Multi-threaded server main

#include "../third_party/httplib.h"
#include "../third_party/json.hpp"
#include "../include/types.hpp"
#include "../include/bruteforce.hpp"
#include "../include/kdtree.hpp"
#include "../include/hnsw.hpp"
#include "../include/ollama.hpp"
#include "../include/chunker.hpp"
#include <iostream>
#include <mutex>
#include <chrono>

using json = nlohmann::json;

// Global Shared Engine Interfaces
HNSWIndex global_hnsw;
KDTree global_kdtree;
BruteForceDB global_flat;

HNSWIndex doc_hnsw; // Document store
OllamaClient ai;
std::mutex db_mutex;
int global_id_counter = 0;
int doc_id_counter = 100000; // Offset for document chunk IDs
int total_vectors = 0;       // Track total inserted vectors

int main() {
    httplib::Server svr;

    // Mount the 'web' folder (which contains index.html) to the root URL '/'
    svr.set_mount_point("/", "./web");

    // CORS Headers
    svr.set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    });

    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
    });

    // Endpoint: Engine stats
    svr.Get("/stats", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(db_mutex);
        json stats = {
            {"total_vectors", total_vectors},
            {"doc_chunks", doc_id_counter - 100000},
            {"engines", {"HNSW", "KD-Tree", "BruteForce"}},
            {"metrics", {"Euclidean", "Cosine", "Manhattan"}},
            {"status", "online"}
        };
        res.set_content(stats.dump(), "application/json");
    });

    // Endpoint: Insert Demo point
    svr.Post("/insert", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            VectorItem item{
                body.at("id").get<int>(),
                body.at("embedding").get<std::vector<float>>(),
                body.at("text").get<std::string>(),
                body.at("category").get<std::string>()
            };

            std::lock_guard<std::mutex> lock(db_mutex);
            global_hnsw.insert(item);
            global_kdtree.insert(item);
            global_flat.insert(item);
            total_vectors++;

            res.set_content(json{{"status", "inserted"}, {"total", total_vectors}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Endpoint: Search with algorithm and metric selection
    svr.Post("/search", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            auto q_vec = body.at("query").get<std::vector<float>>();
            int k = body.at("k").get<int>();
            std::string algo = body.at("algo").get<std::string>();
            std::string metric = body.value("metric", "euclidean");

            std::vector<SearchResult> results;
            auto start = std::chrono::high_resolution_clock::now();

            {
                std::lock_guard<std::mutex> lock(db_mutex);
                if (algo == "hnsw") {
                    results = global_hnsw.search(q_vec, k);
                } else if (algo == "kdtree") {
                    results = global_kdtree.search(q_vec, k);
                } else {
                    results = global_flat.search(q_vec, k, metric);
                }
            }

            auto end = std::chrono::high_resolution_clock::now();
            double latency = std::chrono::duration<double, std::micro>(end - start).count();

            json out_list = json::array();
            for (const auto& r : results) {
                out_list.push_back({{"id", r.id}, {"distance", r.distance}, {"text", r.text}, {"category", r.category}});
            }

            res.set_content(json{{"results", out_list}, {"latency_us", latency}, {"algorithm", algo}, {"metric", metric}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Endpoint: Benchmark — compare all algorithms × all metrics
    svr.Post("/benchmark", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            auto q_vec = body.at("query").get<std::vector<float>>();
            int k = body.value("k", 2);
            int iterations = body.value("iterations", 10);

            json bench_results = json::array();

            // Helper lambda to benchmark a single config
            auto run_bench = [&](const std::string& algo_name, const std::string& metric_name, int iters) {
                double total_us = 0.0;
                std::vector<SearchResult> last_results;

                for (int i = 0; i < iters; ++i) {
                    auto start = std::chrono::high_resolution_clock::now();
                    {
                        std::lock_guard<std::mutex> lock(db_mutex);
                        if (algo_name == "hnsw") {
                            last_results = global_hnsw.search(q_vec, k);
                        } else if (algo_name == "kdtree") {
                            last_results = global_kdtree.search(q_vec, k);
                        } else {
                            last_results = global_flat.search(q_vec, k, metric_name);
                        }
                    }
                    auto end = std::chrono::high_resolution_clock::now();
                    total_us += std::chrono::duration<double, std::micro>(end - start).count();
                }

                double avg_latency = total_us / iters;
                int matched_id = last_results.empty() ? -1 : last_results[0].id;
                float matched_dist = last_results.empty() ? -1.0f : last_results[0].distance;

                bench_results.push_back({
                    {"algorithm", algo_name},
                    {"metric", metric_name},
                    {"avg_latency_us", avg_latency},
                    {"iterations", iters},
                    {"top_match_id", matched_id},
                    {"top_match_distance", matched_dist}
                });
            };

            // Run all combinations
            std::vector<std::string> algos = {"hnsw", "kdtree", "flat"};
            std::vector<std::string> metrics = {"euclidean", "cosine", "manhattan"};

            for (const auto& algo : algos) {
                for (const auto& metric : metrics) {
                    run_bench(algo, metric, iterations);
                }
            }

            res.set_content(json{{"benchmarks", bench_results}, {"k", k}, {"dimensions", q_vec.size()}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Endpoint: RAG ingestion
    svr.Post("/doc/insert", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            std::string text = body.at("text").get<std::string>();
            std::string title = body.at("title").get<std::string>();

            auto chunks = chunk_text(text, 200, 30);
            int count = 0;

            for (const auto& chunk : chunks) {
                std::vector<float> emb = ai.get_embedding(chunk);
                if (emb.empty()) continue;

                VectorItem item{
                    doc_id_counter++,
                    emb,
                    chunk,
                    title
                };

                std::lock_guard<std::mutex> lock(db_mutex);
                doc_hnsw.insert(item);
                count++;
            }

            res.set_content(json{{"status", "ingested"}, {"chunks", count}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Endpoint: RAG doc list
    svr.Get("/doc/list", [](const httplib::Request&, httplib::Response& res) {
        try {
            std::lock_guard<std::mutex> lock(db_mutex);
            auto items = doc_hnsw.get_all_items();
            json out = json::array();
            for (const auto& item : items) {
                out.push_back({
                    {"id", item.id},
                    {"category", item.category},
                    {"text", item.text},
                    {"embedding", item.embedding}
                });
            }
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Endpoint: RAG Q&A Pipeline
    svr.Post("/doc/ask", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = json::parse(req.body);
            std::string question = body.at("question").get<std::string>();

            // 1. Vectorize query
            std::vector<float> q_emb = ai.get_embedding(question);
            if (q_emb.empty()) {
                res.status = 500;
                res.set_content(json{{"error", "Failed to get embedding from Ollama."}}.dump(), "application/json");
                return;
            }

            // 2. Fetch context documents from HNSW Index
            std::vector<SearchResult> matches;
            {
                std::lock_guard<std::mutex> lock(db_mutex);
                matches = doc_hnsw.search(q_emb, 3);
            }

            // 3. Assemble Prompt
            std::string context = "";
            for (const auto& m : matches) {
                context += "Source: " + m.category + "\nContent: " + m.text + "\n---\n";
            }

            std::string prompt = "Instructions: Answer the question using only the provided context references. If the context does not contain the answer, state that the information is missing.\n\n"
                                 "Context:\n" + context + "\n"
                                 "Question: " + question + "\n"
                                 "Answer:";

            // 4. Generate answer
            std::string answer = ai.generate_answer(prompt);

            json response = {
                {"answer", answer},
                {"references", json::array()}
            };
            for (const auto& m : matches) {
                response["references"].push_back({{"id", m.id}, {"title", m.category}, {"content", m.text}});
            }

            res.set_content(response.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    std::cout << "\n";
    std::cout << "  ╔══════════════════════════════════════════════╗\n";
    std::cout << "  ║  VectorDB Engine v1.0                       ║\n";
    std::cout << "  ║  HNSW · KD-Tree · BruteForce                ║\n";
    std::cout << "  ║  Listening on http://localhost:8080          ║\n";
    std::cout << "  ╚══════════════════════════════════════════════╝\n";
    std::cout << "\n";

    svr.listen("0.0.0.0", 8080);
    return 0;
}