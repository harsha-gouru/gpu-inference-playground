"""Benchmarking utilities: timing, VRAM tracking, results formatting."""

import json
import time
import os
from datetime import datetime
from contextlib import contextmanager

import torch

from config import RESULTS_DIR


def get_vram_mb():
    """Get current GPU VRAM usage in MB."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1024 / 1024


def get_vram_reserved_mb():
    """Get reserved (cached) GPU VRAM in MB."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_reserved() / 1024 / 1024


def reset_vram_stats():
    """Reset peak VRAM tracking."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def get_peak_vram_mb():
    """Get peak VRAM usage since last reset."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024 / 1024


@contextmanager
def track_vram():
    """Context manager that yields a dict with vram_before, vram_after, vram_peak."""
    reset_vram_stats()
    stats = {}
    stats["vram_before_mb"] = get_vram_mb()
    yield stats
    stats["vram_after_mb"] = get_vram_mb()
    stats["vram_peak_mb"] = get_peak_vram_mb()


class Timer:
    """Simple timer for benchmarking."""

    def __init__(self):
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self.start_time


def calc_tokens_per_sec(num_tokens, elapsed_sec):
    """Calculate tokens per second."""
    if elapsed_sec <= 0:
        return 0.0
    return num_tokens / elapsed_sec


def print_table(headers, rows):
    """Print a formatted table to stdout."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    fmt = " | ".join(f"{{:<{w}}}" for w in col_widths)
    sep = "-+-".join("-" * w for w in col_widths)

    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*[str(v) for v in row]))
    print()


def save_results(benchmark_name, data):
    """Save benchmark results as JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{benchmark_name}_{timestamp}.json"
    filepath = os.path.join(RESULTS_DIR, filename)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Results saved to {filepath}")
    return filepath
