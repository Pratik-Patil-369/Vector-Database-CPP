# VectorDB — High-Performance Vector Search Engine

A custom **Vector Search Engine** built from scratch in **C++17**, featuring multiple indexing algorithms, distance metrics, and a full **RAG (Retrieval-Augmented Generation)** pipeline via **Ollama**.

![C++17](https://img.shields.io/badge/C++17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![REST API](https://img.shields.io/badge/REST_API-8b5cf6?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-RAG-10b981?style=flat-square)

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   Web Dashboard                       │
│          PCA Visualizer · Benchmark · RAG Chat        │
├──────────────────────────────────────────────────────┤
│                  REST API (httplib)                    │
│   /insert  /search  /benchmark  /doc/insert  /doc/ask │
├──────────────────────────────────────────────────────┤
│              Vector Search Engines                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │   HNSW   │  │ KD-Tree  │  │  Brute Force     │   │
│  │ O(log N) │  │ Spatial  │  │  O(N) baseline   │   │
│  └──────────┘  └──────────┘  └──────────────────┘   │
├──────────────────────────────────────────────────────┤
│              Distance Metrics                         │
│   Euclidean (L2) · Cosine Similarity · Manhattan (L1) │
├──────────────────────────────────────────────────────┤
│             Ollama Integration                        │
│   nomic-embed-text (Embeddings) · llama3.1 (Generate) │
└──────────────────────────────────────────────────────┘
```

## Features

### Search Algorithms
- **HNSW (Hierarchical Navigable Small World)** — O(log N) approximate nearest-neighbor search with configurable hyperparameters (M=16, ef_construction=200)
- **KD-Tree** — Spatial binary tree with hyper-slab pruning for structured indexing
- **Brute Force** — Exact linear scan baseline using STL containers for ground-truth comparison

### Distance Metrics
- **Euclidean Distance (L2)** — Standard geometric distance
- **Cosine Similarity** — Angular distance for normalized embeddings
- **Manhattan Distance (L1)** — Taxicab metric for sparse vectors

### RAG Pipeline
- **Document Ingestion** — Sliding-window text chunker (200-word chunks, 30-word overlap)
- **Embedding** — Via Ollama's `nomic-embed-text` model
- **Retrieval** — Top-K context retrieval from HNSW index
- **Generation** — Context-grounded answer generation via `llama3.1`

### Web Dashboard
- **PCA Visualizer** — Real-time 2D projection using Power Iteration method
- **Benchmark Suite** — Compare all 9 algorithm × metric combinations with latency charts
- **RAG Chat** — Interactive document ingestion and Q&A interface

---

## Quick Start

### Prerequisites
- C++17 compatible compiler (g++, MSVC, clang)
- CMake 3.12+
- [Ollama](https://ollama.com) (for RAG features)

### Build & Run

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/VectorDB.git
cd VectorDB

# Build
mkdir build && cd build
cmake ..
make        # or: cmake --build .

# Copy web folder into build directory
cp -r ../web ./web

# Run
./db_engine
```

The server starts at **http://localhost:8080**

### Ollama Setup (Optional — for RAG)

```bash
# Install Ollama, then pull models:
ollama pull nomic-embed-text
ollama pull llama3.1
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/stats` | GET | Engine status, vector count, available engines/metrics |
| `/insert` | POST | Insert a vector with embedding, text, and category |
| `/search` | POST | Search by algorithm (hnsw/kdtree/flat) and metric |
| `/benchmark` | POST | Run all 9 algo×metric combinations with averaged latency |
| `/doc/insert` | POST | Ingest document → chunk → embed → index |
| `/doc/ask` | POST | RAG Q&A: embed question → retrieve context → generate answer |

### Example: Search

```bash
curl -X POST http://localhost:8080/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": [0.9,0.1,0.0,0.0,0.8,0.2,0.0,0.0,0.9,0.0,0.0,0.0,0.7,0.1,0.0,0.0],
    "k": 2,
    "algo": "hnsw",
    "metric": "euclidean"
  }'
```

### Example: Benchmark

```bash
curl -X POST http://localhost:8080/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "query": [0.9,0.1,0.0,0.0,0.8,0.2,0.0,0.0,0.9,0.0,0.0,0.0,0.7,0.1,0.0,0.0],
    "k": 2,
    "iterations": 100
  }'
```

---

## Project Structure

```
VectorDB/
├── CMakeLists.txt            # Build configuration
├── README.md                 # This file
├── include/
│   ├── types.hpp             # VectorItem and SearchResult structs
│   ├── metrics.hpp           # Euclidean, Cosine, Manhattan distance functions
│   ├── hnsw.hpp              # HNSW graph index implementation
│   ├── kdtree.hpp            # KD-Tree spatial index implementation
│   ├── bruteforce.hpp        # Brute-force linear scan baseline
│   ├── ollama.hpp            # Ollama HTTP client (embed + generate)
│   └── chunker.hpp           # Sliding-window text chunker
├── src/
│   └── server.cpp            # REST API server (httplib)
├── web/
│   └── index.html            # Dashboard frontend
└── third_party/
    ├── httplib.h              # cpp-httplib (HTTP server)
    └── json.hpp              # nlohmann/json (JSON parsing)
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | C++17 |
| Build System | CMake |
| HTTP Server | cpp-httplib (header-only) |
| JSON | nlohmann/json (header-only) |
| Embeddings | Ollama (nomic-embed-text) |
| Generation | Ollama (llama3.1) |
| Frontend | Vanilla JS, Canvas API, CSS3 |

---

## License

MIT
