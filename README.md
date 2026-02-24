# GPU Inference Playground

Benchmark and experiment with LLM inference techniques on GPU. Run a script, get results, learn.

## Setup

```bash
pip install -r requirements.txt
export HF_TOKEN=your_token_here
```

## Benchmarks

Each script is standalone — run any one independently:

| Script | What it tests |
|--------|--------------|
| `01_kv_cache.py` | KV cache on vs off, speedup across sequence lengths |
| `02_quantization.py` | fp16 vs int8 vs int4 — speed/memory/quality tradeoff |
| `03_batched_inference.py` | Throughput scaling with batch size 1→16 |
| `04_flash_attention.py` | FlashAttention2 vs SDPA vs eager attention |
| `05_speculative_decoding.py` | Draft+verify with small/large model pair |
| `06_continuous_batching.py` | vLLM continuous batching vs sequential |
| `07_model_comparison.py` | Same prompts across multiple models |

```bash
python benchmarks/01_kv_cache.py
```

Results auto-save to `results/` as JSON.

## Serving

```bash
# Simple FastAPI server
python serve/simple_api.py --model qwen3-4b --port 8000

# vLLM OpenAI-compatible server
python serve/vllm_serve.py --model qwen3-4b --port 8000
```

## Models

Configured in `config.py`: Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B.
