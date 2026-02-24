#!/usr/bin/env python3
"""Benchmark: Speculative decoding with draft + verification model.

Uses a small draft model to propose tokens, verified by a larger model
in a single forward pass. Measures acceptance rate and speedup.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import MODELS, HF_TOKEN, DEVICE, DTYPE, DEFAULT_WARMUP_RUNS
from utils.bench import Timer, calc_tokens_per_sec, print_table, save_results
from utils.models import load_model_and_tokenizer, generate
from utils.prompts import MEDIUM_PROMPTS

DRAFT_MODEL = "qwen3-0.6b"
TARGET_MODEL = "qwen3-4b"
MAX_NEW_TOKENS = 200
SPECULATIVE_K = 5  # tokens to draft per step
NUM_RUNS = 3


@torch.no_grad()
def speculative_generate(target_model, draft_model, tokenizer, prompt, max_new_tokens, k=5):
    """Simple speculative decoding implementation."""
    inputs = tokenizer(prompt, return_tensors="pt").to(target_model.device)
    input_ids = inputs["input_ids"]

    total_generated = 0
    total_accepted = 0
    total_drafted = 0

    while total_generated < max_new_tokens:
        # Draft k tokens with small model
        draft_ids = input_ids.clone()
        for _ in range(k):
            draft_out = draft_model(draft_ids)
            next_token = draft_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            draft_ids = torch.cat([draft_ids, next_token], dim=-1)

        draft_tokens = draft_ids[:, input_ids.shape[1]:]
        total_drafted += draft_tokens.shape[1]

        # Verify all draft tokens with target model in one pass
        target_out = target_model(draft_ids)
        target_logits = target_out.logits[:, input_ids.shape[1] - 1:-1, :]
        target_tokens = target_logits.argmax(dim=-1)

        # Find first disagreement
        matches = (target_tokens[:, :draft_tokens.shape[1]] == draft_tokens).squeeze(0)
        if matches.all():
            accepted = draft_tokens.shape[1]
            # Also get the next token from target
            bonus = target_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([draft_ids, bonus], dim=-1)
            total_generated += accepted + 1
            total_accepted += accepted
        else:
            first_mismatch = matches.int().argmin().item()
            accepted = first_mismatch
            # Use target's token at mismatch point
            correct_token = target_tokens[:, first_mismatch:first_mismatch + 1]
            input_ids = torch.cat([
                input_ids, draft_tokens[:, :accepted], correct_token
            ], dim=-1)
            total_generated += accepted + 1
            total_accepted += accepted

        if input_ids[0, -1].item() == tokenizer.eos_token_id:
            break

    acceptance_rate = total_accepted / total_drafted if total_drafted > 0 else 0
    output = tokenizer.decode(input_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return output, total_generated, acceptance_rate


def main():
    print(f"Draft model: {DRAFT_MODEL} ({MODELS[DRAFT_MODEL]})")
    print(f"Target model: {TARGET_MODEL} ({MODELS[TARGET_MODEL]})")
    print(f"Speculative K: {SPECULATIVE_K}\n")

    # Load both models
    target_model, tokenizer = load_model_and_tokenizer(MODELS[TARGET_MODEL])
    draft_model, _ = load_model_and_tokenizer(MODELS[DRAFT_MODEL])

    prompt = MEDIUM_PROMPTS[0]
    all_results = []

    # Warmup
    for _ in range(DEFAULT_WARMUP_RUNS):
        generate(target_model, tokenizer, prompt, 50)

    # Baseline: standard autoregressive
    print("Running baseline (standard autoregressive)...")
    baseline_times = []
    baseline_tokens = []
    for _ in range(NUM_RUNS):
        with Timer() as t:
            _, n_tokens = generate(target_model, tokenizer, prompt, MAX_NEW_TOKENS)
        baseline_times.append(t.elapsed)
        baseline_tokens.append(n_tokens)

    baseline_time = sum(baseline_times) / len(baseline_times)
    baseline_tps = calc_tokens_per_sec(
        sum(baseline_tokens) / len(baseline_tokens), baseline_time
    )

    # Speculative decoding
    print("Running speculative decoding...")
    spec_times = []
    spec_tokens = []
    acceptance_rates = []
    for _ in range(NUM_RUNS):
        with Timer() as t:
            _, n_tokens, acc_rate = speculative_generate(
                target_model, draft_model, tokenizer, prompt, MAX_NEW_TOKENS, SPECULATIVE_K
            )
        spec_times.append(t.elapsed)
        spec_tokens.append(n_tokens)
        acceptance_rates.append(acc_rate)

    spec_time = sum(spec_times) / len(spec_times)
    spec_tps = calc_tokens_per_sec(
        sum(spec_tokens) / len(spec_tokens), spec_time
    )
    avg_acceptance = sum(acceptance_rates) / len(acceptance_rates)
    speedup = baseline_time / spec_time if spec_time > 0 else 0

    headers = ["Method", "Time (s)", "Tok/s", "Acceptance Rate", "Speedup"]
    rows = [
        ["Autoregressive", f"{baseline_time:.2f}", f"{baseline_tps:.1f}", "—", "1.00x"],
        ["Speculative", f"{spec_time:.2f}", f"{spec_tps:.1f}", f"{avg_acceptance:.1%}", f"{speedup:.2f}x"],
    ]
    print()
    print_table(headers, rows)

    all_results = {
        "draft_model": DRAFT_MODEL,
        "target_model": TARGET_MODEL,
        "speculative_k": SPECULATIVE_K,
        "baseline_time": baseline_time,
        "baseline_tps": baseline_tps,
        "speculative_time": spec_time,
        "speculative_tps": spec_tps,
        "acceptance_rate": avg_acceptance,
        "speedup": speedup,
    }
    save_results("05_speculative_decoding", all_results)


if __name__ == "__main__":
    main()
