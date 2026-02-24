#!/usr/bin/env python3
"""Benchmark: KV Cache on vs off across varying sequence lengths.

Demonstrates how KV cache avoids recomputing attention for past tokens,
with speedup increasing as sequences get longer.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from config import MODELS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_WARMUP_RUNS, DEFAULT_BENCH_RUNS
from utils.bench import Timer, track_vram, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer, generate

# Sequence lengths to test (approximate input token counts)
SEQ_LENGTHS = [100, 300, 500, 1000, 2000]
TEST_MODELS = ["qwen3-0.6b", "qwen3-4b"]
MAX_NEW_TOKENS = 100


def make_prompt(target_tokens, tokenizer):
    """Create a prompt of approximately target_tokens length."""
    base = "Repeat the following text: " + "The quick brown fox jumps over the lazy dog. " * 200
    ids = tokenizer.encode(base)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def bench_kv_cache(model, tokenizer, prompt, use_cache, num_runs):
    """Run generation multiple times and return average stats."""
    times = []
    token_counts = []

    for _ in range(num_runs):
        with Timer() as t:
            _, n_tokens = generate(model, tokenizer, prompt, MAX_NEW_TOKENS, use_cache=use_cache)
        times.append(t.elapsed)
        token_counts.append(n_tokens)

    avg_time = sum(times) / len(times)
    avg_tokens = sum(token_counts) / len(token_counts)
    return avg_time, avg_tokens


def main():
    all_results = []

    for model_key in TEST_MODELS:
        model_name = MODELS[model_key]
        print(f"\n{'='*60}")
        print(f"Model: {model_key} ({model_name})")
        print(f"{'='*60}")

        model, tokenizer = load_model_and_tokenizer(model_name)

        headers = ["Seq Len", "Cache", "Time (s)", "Tok/s", "Speedup"]
        rows = []

        for seq_len in SEQ_LENGTHS:
            prompt = make_prompt(seq_len, tokenizer)
            actual_len = len(tokenizer.encode(prompt))

            # Warmup
            for _ in range(DEFAULT_WARMUP_RUNS):
                generate(model, tokenizer, prompt, MAX_NEW_TOKENS, use_cache=True)

            # Bench cache=False
            time_no_cache, tokens_no_cache = bench_kv_cache(
                model, tokenizer, prompt, use_cache=False, num_runs=DEFAULT_BENCH_RUNS
            )
            # Bench cache=True
            time_cache, tokens_cache = bench_kv_cache(
                model, tokenizer, prompt, use_cache=True, num_runs=DEFAULT_BENCH_RUNS
            )

            speedup = time_no_cache / time_cache if time_cache > 0 else 0
            tps_no_cache = calc_tokens_per_sec(tokens_no_cache, time_no_cache)
            tps_cache = calc_tokens_per_sec(tokens_cache, time_cache)

            rows.append([actual_len, "OFF", f"{time_no_cache:.2f}", f"{tps_no_cache:.1f}", "—"])
            rows.append([actual_len, "ON", f"{time_cache:.2f}", f"{tps_cache:.1f}", f"{speedup:.2f}x"])

            all_results.append({
                "model": model_key,
                "seq_len": actual_len,
                "cache_off_time": time_no_cache,
                "cache_on_time": time_cache,
                "cache_off_tps": tps_no_cache,
                "cache_on_tps": tps_cache,
                "speedup": speedup,
            })

        print_table(headers, rows)

        del model
        torch.cuda.empty_cache()

    save_results("01_kv_cache", all_results)


if __name__ == "__main__":
    main()
