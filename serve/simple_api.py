#!/usr/bin/env python3
"""Simple FastAPI server wrapping a HuggingFace model.

Usage:
    python serve/simple_api.py [--model qwen3-4b] [--port 8000]

Test:
    curl -X POST http://localhost:8000/generate \
      -H "Content-Type: application/json" \
      -d '{"prompt": "Hello, world!", "max_new_tokens": 100}'
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import time
import torch
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from config import MODELS, DEFAULT_MAX_NEW_TOKENS
from utils.models import load_model_and_tokenizer

app = FastAPI(title="GPU Inference Playground API")

model = None
tokenizer = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = 0.0
    do_sample: bool = False


class GenerateResponse(BaseModel):
    text: str
    tokens_generated: int
    elapsed_sec: float
    tok_per_sec: float


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=req.do_sample,
            temperature=req.temperature if req.do_sample else None,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    new_tokens = outputs.shape[1] - input_len
    text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

    return GenerateResponse(
        text=text,
        tokens_generated=new_tokens,
        elapsed_sec=round(elapsed, 3),
        tok_per_sec=round(new_tokens / elapsed, 1) if elapsed > 0 else 0,
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": model.config._name_or_path if model else None}


def main():
    global model, tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-4b", choices=list(MODELS.keys()))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    model_name = MODELS[args.model]
    print(f"Loading {args.model} ({model_name})...")
    model, tokenizer = load_model_and_tokenizer(model_name)
    print(f"Model loaded. Serving on port {args.port}")

    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
