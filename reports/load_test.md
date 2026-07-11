# Load Test Report: Day 21 — Concurrency Performance Analysis

## Executive Summary
This report analyzes the concurrent performance of the leaf disease detection API running inside a Docker container on CPU-only infrastructure. By simulating **20 concurrent clients** continuously sending validation requests to the `/predict` endpoint for **60 seconds**, we evaluate system throughput, queue delay, latency metrics, and failure rates to establish deployment margins.

---

## 1. Environment & Setup Configuration
*   **Target URL**: `http://localhost:8000/predict`
*   **Deployment Medium**: Docker container (`python:3.11-slim`) running on locally mapped ports.
*   **Active Model**: ResNet18 Transfer Classifier (`resnet18_leaf_best.pth`).
*   **Test Client Concurrency**: 20 threads.
*   **Total Duration**: 60 seconds (following a 3-request warmup).
*   **Payload Size**: Standard `apple_healthy.jpg` multipart form payload (~100KB).

---

## 2. Benchmark Performance Results
The load test ran with 100% success rate under continuous traffic stress. Detailed metrics below:

| Metric | Result Value |
| :--- | :--- |
| **Total Simulated Requests** | 2,907 |
| **Total Test Duration** | 60.39 seconds |
| **Throughput (RPS)** | **48.14 req/s** |
| **Error Rate** | **0.00%** (0 errors) |
| **Average Latency** | 389.0 ms |
| **Median (p50) Latency** | **389.8 ms** |
| **p90 Latency** | 464.6 ms |
| **p95 Latency** | **488.6 ms** |
| **p99 Latency** | 559.1 ms |

---

## 3. Bottleneck Identification & Analysis

Under concurrent load tests, CPU usage for the dockerized process spiked towards 100%. Analysis reveals three primary bottlenecks limiting higher scalability:

1. **GIL (Global Interpreter Lock) & Single Uvicorn Process**:
   * FastAPI/Uvicorn is currently configured to run a single ASGI worker process. Although FastAPI handles I/O asynchronously (`async/await`), PyTorch inference and image parsing (`PIL.Image`) are CPU-heavy synchronous operations. Consequently, multiple incoming request threads get serialized, blocking the GIL and leading to queue delays.
2. **CPU-Bound PyTorch Inference**:
   * Each prediction runs a deep learning forward pass using PyTorch's CPU execution path. Unlike lightweight APIs, ML inference is extremely arithmetic-intensive. A single thread executing the forward pass locks execution resources during model computation.
3. **Repeated Disk I/O & Preprocessing Overhead**:
   * Processing includes verifying the file format, decoding image bytes asynchronously, resizing, normalizing, and converting to a PyTorch tensor. On low-power edge units, decoding compressed JPEGs repeatedly is CPU-restrictive.

---

## 4. Scaling Recommendations

To support edge scalability and cope with inspection peak bursts, we recommend implementing the following optimization:

*   **Multi-Worker Process Scaling (Gunicorn + Uvicorn Workers)**:
    *   Deploying Uvicorn with multiple worker processes (typically 2 to 4 per CPU core) will bypass the single-GIL bottleneck. Gunicorn acts as a master process handling requests and routing them to localized Uvicorn subprocess workers, distributing CPU-heavy inference loads across physical CPU cores.
*   **Model Compilation to ONNX Runtime**:
    *   Convert target `.pth` PyTorch models to standard **ONNX (Open Neural Network Exchange)** format. ONNX Runtime incorporates highly optimized C++ inference backends for CPU architectures (such as AVX512 vectorization), reducing latency by **2x to 5x** on CPU hardware and lowering the RAM footprint of the container.
*   **Tensor Batching Queue**:
    *   Integrate a request queue to batch single images into a unified PyTorch tensor (e.g. Batch Size 8 or 16) before calling the PyTorch classifier forward pass. Batching leverages parallel linear algebra operations, saving massive overhead compared to processing images sequentially.

---

## 5. Capacity Recommendations (v1.0 SLA Limit)
For this v1.0 version (running on edge CPU hardware):
*   **Max recommended concurrent users**: **15 concurrent requests**.
*   **Recommended request buffer**: To maintain latency guarantees below **500ms (p95)**, traffic should not exceed **30 requests per second (RPS)**.
