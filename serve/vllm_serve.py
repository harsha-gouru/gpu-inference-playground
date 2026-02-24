#!/usr/bin/env python3
"""vLLM OpenAI-compatible server launcher.

Usage:
    python serve/vllm_serve.py [--model qwen3-4b] [--port 8000]

Test:
    curl http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{"model": "Qwen/Qwen3-4B", "prompt": "Hello!", "max_tokens": 100}'
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import subprocess
from config import MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-4b", choices=list(MODELS.keys()))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()

    model_name = MODELS[args.model]
    print(f"Starting vLLM server with {args.model} ({model_name})")
    print(f"Port: {args.port}, Max model len: {args.max_model_len}")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_name,
        "--port", str(args.port),
        "--dtype", "float16",
        "--max-model-len", str(args.max_model_len),
    ]

    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)


if __name__ == "__main__":
    main()
