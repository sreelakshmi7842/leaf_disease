import concurrent.futures
import time
import statistics
import requests
import os
import sys

URL = "http://localhost:8000/predict"
IMAGE = "tests/fixtures/apple_healthy.jpg"

def warmup(times=3):
    print("=== Start Warmup Phase ===")
    if not os.path.exists(IMAGE):
        print(f"Error: Fixture image not found at {IMAGE}")
        sys.exit(1)
        
    for i in range(times):
        try:
            with open(IMAGE, "rb") as f:
                r = requests.post(
                    URL, 
                    files={"file": (os.path.basename(IMAGE), f, "image/jpeg")}, 
                    timeout=10
                )
            print(f"Warmup Request {i+1}: HTTP {r.status_code}")
        except Exception as e:
            print(f"Warmup Request {i+1} Failed: {e}")
    print("=== Warmup Phase Completed ===\n")

def client_worker(duration_secs):
    """
    Sustained worker loop making sequential POST requests on /predict for duration_secs.
    Uses requests.Session to reuse TCP connections.
    """
    results = []
    end_time = time.time() + duration_secs
    session = requests.Session()
    
    while time.time() < end_time:
        try:
            with open(IMAGE, "rb") as f:
                t0 = time.perf_counter()
                r = session.post(
                    URL, 
                    files={"file": (os.path.basename(IMAGE), f, "image/jpeg")}, 
                    timeout=5
                )
                elapsed = time.perf_counter() - t0
                results.append((r.status_code, elapsed))
        except Exception:
            results.append((500, 0.0))
        # Small delay of 10ms between requests to simulate realistic pace and context
        time.sleep(0.015)
        
    return results

def run_load_test(concurrency=20, duration=60):
    print(f"Starting load test targeting: {URL}")
    print(f"Concurrency: {concurrency} clients | Duration: {duration} seconds...")
    test_start = time.time()
    
    all_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(client_worker, duration) for _ in range(concurrency)]
        for fut in concurrent.futures.as_completed(futures):
            all_results.extend(fut.result())
            
    total_elapsed = time.time() - test_start
    total_requests = len(all_results)
    
    # Process results
    latencies = []
    errors = 0
    
    for code, elapsed in all_results:
        if code == 200:
            latencies.append(elapsed)
        else:
            errors += 1
            
    # Calculate stats
    error_rate = (errors / total_requests) * 100 if total_requests > 0 else 100.0
    rps = total_requests / total_elapsed if total_elapsed > 0 else 0
    
    print("\n================ LOAD TEST RESULTS ================")
    print(f"Total Requests:      {total_requests}")
    print(f"Total Test Duration: {total_elapsed:.2f} seconds")
    print(f"Throughput (RPS):    {rps:.2f} req/sec")
    print(f"Error Rate:         {error_rate:.2f}% ({errors} errors)")
    
    if latencies:
        latencies_ms = [l * 1000 for l in latencies]
        p50 = statistics.median(latencies_ms)
        p90 = percent_percentile(latencies_ms, 90)
        p95 = percent_percentile(latencies_ms, 95)
        p99 = percent_percentile(latencies_ms, 99)
        avg = sum(latencies_ms) / len(latencies_ms)
        
        print(f"Average Latency:     {avg:.1f}ms")
        print(f"Median (p50) Latency:{p50:.1f}ms")
        print(f"p90 Latency:         {p90:.1f}ms")
        print(f"p95 Latency:         {p95:.1f}ms")
        print(f"p99 Latency:         {p99:.1f}ms")
    else:
        print("No successful responses recorded. Cannot calculate latency statistics.")
    print("===================================================\n")

def percent_percentile(data, idx):
    """Simple percentile calculation helper."""
    size = len(data)
    if size == 0:
        return 0.0
    sorted_data = sorted(data)
    pos = (size - 1) * (idx / 100.0)
    frac = pos - int(pos)
    if pos >= size - 1:
        return sorted_data[-1]
    return sorted_data[int(pos)] * (1.0 - frac) + sorted_data[int(pos) + 1] * frac

if __name__ == "__main__":
    warmup(times=3)
    run_load_test(concurrency=20, duration=60)
