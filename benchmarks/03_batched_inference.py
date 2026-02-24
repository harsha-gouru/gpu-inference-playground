#!/usr/bin/env python3
"""Benchmark: Single vs batched inference.

Shows how GPUs are underutilized with batch_size=1 and how throughput
scales with larger batches.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from config import MODELS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_WARMUP_RUNS
from utils.bench import Timer, track_vram, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer
from utils.prompts import SHORT_PROMPTS, MEDIUM_PROMPTS

BATCH_SIZES = [1, 2, 4, 8, 16]
TEST_MODEL = "qwen3-4b"
MAX_NEW_TOKENS = 100
NUM_RUNS = 3


def batched_generate(model, tokenizer, prompts, max_new_tokens):
    """Generate for a batch of prompts."""
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    total_new_tokens = sum(
        (outputs[i] != tokenizer.pad_token_id).sum().item() - input_len
        for i in range(outputs.shape[0])
    )
    return total_new_tokens


def main():
    model_name = MODELS[TEST_MODEL]
    print(f"Model: {TEST_MODEL} ({model_name})")
    print(f"Max new tokens per prompt: {MAX_NEW_TOKENS}\n")

    model, tokenizer = load_model_and_tokenizer(model_name)

    # Build prompt pool
    all_prompts = (SHORT_PROMPTS + MEDIUM_PROMPTS) * 4  # enough for batch=16

    headers = ["Batch Size", "Total Tok/s", "Latency/req (s)", "VRAM Peak (MB)"]
    rows = []
    all_results = []

    for bs in BATCH_SIZES:
        prompts = all_prompts[:bs]

        # Warmup
        for _ in range(DEFAULT_WARMUP_RUNS):
            batched_generate(model, tokenizer, prompts, MAX_NEW_TOKENS)

        times = []
        token_counts = []
        for _ in range(NUM_RUNS):
            with track_vram() as vram:
                with Timer() as t:
                    total_tokens = batched_generate(model, tokenizer, prompts, MAX_NEW_TOKENS)
            times.append(t.elapsed)
            token_counts.append(total_tokens)

        avg_time = sum(times) / len(times)
        avg_tokens = sum(token_counts) / len(token_counts)
        total_tps = calc_tokens_per_sec(avg_tokens, avg_time)
        latency_per_req = avg_time / bs

        rows.append([
            bs,
            f"{total_tps:.1f}",
            f"{latency_per_req:.3f}",
            f"{vram['vram_peak_mb']:.0f}",
        ])
        all_results.append({
            "batch_size": bs,
            "total_tok_per_sec": total_tps,
            "latency_per_req": latency_per_req,
            "vram_peak_mb": vram["vram_peak_mb"],
        })

    print_table(headers, rows)
    save_results("03_batched_inference", all_results)


if __name__ == "__main__":
    main()
