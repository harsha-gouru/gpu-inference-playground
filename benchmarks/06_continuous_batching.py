#!/usr/bin/env python3
"""Benchmark: Continuous batching with vLLM vs sequential serving.

Serves a model with vLLM and benchmarks concurrent request throughput
compared to naive sequential inference.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import time
import json
import subprocess
import signal
from concurrent.futures import ThreadPoolExecutor

from config import MODELS
from utils.bench import print_table, save_results
from utils.prompts import SHORT_PROMPTS, MEDIUM_PROMPTS

TEST_MODEL = "qwen3-4b"
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]
MAX_NEW_TOKENS = 100
VLLM_PORT = 8100


def wait_for_server(url, timeout=120):
    """Wait for vLLM server to be ready."""
    import urllib.request
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(f"{url}/health")
            return True
        except Exception:
            time.sleep(2)
    return False


def send_request(url, prompt, max_tokens):
    """Send a single request to the vLLM server."""
    import urllib.request
    data = json.dumps({
        "model": MODELS[TEST_MODEL],
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    resp = urllib.request.urlopen(req)
    elapsed = time.time() - start
    result = json.loads(resp.read())
    tokens = result["usage"]["completion_tokens"]
    return elapsed, tokens


def main():
    model_name = MODELS[TEST_MODEL]
    url = f"http://localhost:{VLLM_PORT}"
    prompts = (SHORT_PROMPTS + MEDIUM_PROMPTS) * 4

    print(f"Model: {TEST_MODEL} ({model_name})")
    print(f"Starting vLLM server on port {VLLM_PORT}...")

    # Start vLLM server
    server = subprocess.Popen(
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_name,
            "--port", str(VLLM_PORT),
            "--dtype", "float16",
            "--max-model-len", "2048",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        if not wait_for_server(url):
            print("ERROR: vLLM server failed to start")
            return

        print("Server ready!\n")

        headers = ["Concurrency", "Total Tok/s", "Avg Latency (s)", "P99 Latency (s)"]
        rows = []
        all_results = []

        for n_concurrent in CONCURRENCY_LEVELS:
            batch_prompts = prompts[:n_concurrent]

            with ThreadPoolExecutor(max_workers=n_concurrent) as pool:
                start = time.time()
                futures = [
                    pool.submit(send_request, url, p, MAX_NEW_TOKENS)
                    for p in batch_prompts
                ]
                results = [f.result() for f in futures]
                wall_time = time.time() - start

            latencies = [r[0] for r in results]
            total_tokens = sum(r[1] for r in results)
            total_tps = total_tokens / wall_time
            avg_lat = sum(latencies) / len(latencies)
            p99_lat = sorted(latencies)[int(len(latencies) * 0.99)]

            rows.append([
                n_concurrent,
                f"{total_tps:.1f}",
                f"{avg_lat:.3f}",
                f"{p99_lat:.3f}",
            ])
            all_results.append({
                "concurrency": n_concurrent,
                "total_tok_per_sec": total_tps,
                "avg_latency": avg_lat,
                "p99_latency": p99_lat,
                "wall_time": wall_time,
            })

        print_table(headers, rows)
        save_results("06_continuous_batching", all_results)

    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=10)
        print("vLLM server stopped.")


if __name__ == "__main__":
    main()
