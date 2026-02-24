#!/usr/bin/env python3
"""Benchmark: Compare multiple models on the same prompts.

Side-by-side comparison of speed, VRAM, and output quality across models.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from config import MODELS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_WARMUP_RUNS, DEFAULT_BENCH_RUNS
from utils.bench import Timer, track_vram, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer, generate
from utils.prompts import MEDIUM_PROMPTS

TEST_MODELS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b"]


def main():
    prompt = MEDIUM_PROMPTS[0]
    print(f"Prompt: {prompt[:80]}...")
    print(f"Max new tokens: {DEFAULT_MAX_NEW_TOKENS}\n")

    headers = ["Model", "VRAM (MB)", "Time (s)", "Tok/s", "Output Preview"]
    rows = []
    all_results = []

    for model_key in TEST_MODELS:
        model_name = MODELS[model_key]
        print(f"Loading {model_key}...")

        with track_vram() as vram:
            model, tokenizer = load_model_and_tokenizer(model_name)

        # Warmup
        for _ in range(DEFAULT_WARMUP_RUNS):
            generate(model, tokenizer, prompt, DEFAULT_MAX_NEW_TOKENS)

        # Benchmark
        times = []
        token_counts = []
        last_output = ""
        for _ in range(DEFAULT_BENCH_RUNS):
            with Timer() as t:
                text, n_tokens = generate(model, tokenizer, prompt, DEFAULT_MAX_NEW_TOKENS)
            times.append(t.elapsed)
            token_counts.append(n_tokens)
            last_output = text

        avg_time = sum(times) / len(times)
        avg_tokens = sum(token_counts) / len(token_counts)
        tps = calc_tokens_per_sec(avg_tokens, avg_time)
        preview = last_output[:60].replace("\n", " ") + "..."

        rows.append([model_key, f"{vram['vram_peak_mb']:.0f}", f"{avg_time:.2f}", f"{tps:.1f}", preview])
        all_results.append({
            "model": model_key,
            "vram_peak_mb": vram["vram_peak_mb"],
            "avg_time": avg_time,
            "tok_per_sec": tps,
            "output_preview": last_output[:200],
        })

        del model
        torch.cuda.empty_cache()

    print()
    print_table(headers, rows)
    save_results("07_model_comparison", all_results)


if __name__ == "__main__":
    main()
