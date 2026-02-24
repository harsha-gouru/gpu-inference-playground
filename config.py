"""Central configuration for GPU inference playground."""

import os
import torch

# HuggingFace token — set via env var or paste here
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# Models — Qwen family only
MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
}

DEFAULT_MODEL = "qwen3-4b"

# Benchmark defaults
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_WARMUP_RUNS = 2
DEFAULT_BENCH_RUNS = 5

# Results directory
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
