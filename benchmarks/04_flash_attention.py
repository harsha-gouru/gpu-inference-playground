#!/usr/bin/env python3
"""Benchmark: FlashAttention2 vs SDPA vs Eager attention.

Compares speed and memory across attention implementations.
Requires: flash-attn package for flash_attention_2.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from config import MODELS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_WARMUP_RUNS, DEFAULT_BENCH_RUNS
from utils.bench import Timer, track_vram, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer, generate
from utils.prompts import MEDIUM_PROMPTS

TEST_MODEL = "qwen3-4b"
ATTN_IMPLEMENTATIONS = ["eager", "sdpa", "flash_attention_2"]


def main():
    model_name = MODELS[TEST_MODEL]
    prompt = MEDIUM_PROMPTS[0]
    all_results = []

    headers = ["Attention", "Time (s)", "Tok/s", "VRAM Peak (MB)"]
    rows = []

    print(f"Model: {TEST_MODEL} ({model_name})")
    print(f"Prompt: {prompt[:60]}...\n")

    for attn_impl in ATTN_IMPLEMENTATIONS:
        print(f"Loading with attn_implementation={attn_impl}...")

        try:
            with track_vram() as vram:
                model, tokenizer = load_model_and_tokenizer(
                    model_name, attn_implementation=attn_impl
                )
        except Exception as e:
            print(f"  SKIP: {e}\n")
            rows.append([attn_impl, "N/A", "N/A", "N/A"])
            all_results.append({"attention": attn_impl, "error": str(e)})
            continue

        # Warmup
        for _ in range(DEFAULT_WARMUP_RUNS):
            generate(model, tokenizer, prompt, DEFAULT_MAX_NEW_TOKENS)

        # Benchmark
        times = []
        token_counts = []
        for _ in range(DEFAULT_BENCH_RUNS):
            with Timer() as t:
                _, n_tokens = generate(model, tokenizer, prompt, DEFAULT_MAX_NEW_TOKENS)
            times.append(t.elapsed)
            token_counts.append(n_tokens)

        avg_time = sum(times) / len(times)
        avg_tokens = sum(token_counts) / len(token_counts)
        tps = calc_tokens_per_sec(avg_tokens, avg_time)

        rows.append([attn_impl, f"{avg_time:.2f}", f"{tps:.1f}", f"{vram['vram_peak_mb']:.0f}"])
        all_results.append({
            "attention": attn_impl,
            "avg_time": avg_time,
            "tok_per_sec": tps,
            "vram_peak_mb": vram["vram_peak_mb"],
        })

        del model
        torch.cuda.empty_cache()

    print()
    print_table(headers, rows)
    save_results("04_flash_attention", all_results)


if __name__ == "__main__":
    main()
