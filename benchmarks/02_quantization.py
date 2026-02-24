#!/usr/bin/env python3
"""Benchmark: fp16 vs int8 vs int4 quantization.

Measures tok/s, VRAM usage, and output quality tradeoffs using bitsandbytes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from config import MODELS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_WARMUP_RUNS, DEFAULT_BENCH_RUNS
from utils.bench import Timer, track_vram, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer, generate
from utils.prompts import MEDIUM_PROMPTS

TEST_MODELS = ["qwen3-4b", "qwen3-8b"]
QUANT_MODES = [None, "int8", "int4"]
QUANT_LABELS = {None: "fp16", "int8": "int8", "int4": "int4"}


def compute_perplexity(model, tokenizer, text):
    """Compute perplexity on a reference text."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return torch.exp(outputs.loss).item()


def main():
    reference = (
        "The transformer architecture introduced in Attention Is All You Need "
        "revolutionized natural language processing by replacing recurrent layers "
        "with self-attention mechanisms allowing parallel processing of sequences."
    )
    all_results = []

    for model_key in TEST_MODELS:
        model_name = MODELS[model_key]
        print(f"\n{'='*60}")
        print(f"Model: {model_key} ({model_name})")
        print(f"{'='*60}")

        headers = ["Quant", "VRAM (MB)", "Tok/s", "Perplexity"]
        rows = []

        for quant in QUANT_MODES:
            label = QUANT_LABELS[quant]
            print(f"\nLoading {label}...")

            with track_vram() as vram:
                model, tokenizer = load_model_and_tokenizer(model_name, quantization=quant)

            # Warmup
            prompt = MEDIUM_PROMPTS[0]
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

            ppl = compute_perplexity(model, tokenizer, reference)

            rows.append([label, f"{vram['vram_peak_mb']:.0f}", f"{tps:.1f}", f"{ppl:.2f}"])
            all_results.append({
                "model": model_key,
                "quantization": label,
                "vram_peak_mb": vram["vram_peak_mb"],
                "tok_per_sec": tps,
                "perplexity": ppl,
            })

            del model
            torch.cuda.empty_cache()

        print_table(headers, rows)

    save_results("02_quantization", all_results)


if __name__ == "__main__":
    main()
