"""Model loading helpers for various configurations."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEVICE, DTYPE, HF_TOKEN

_TOKEN = HF_TOKEN if HF_TOKEN else None


def load_model_and_tokenizer(
    model_name,
    quantization=None,
    attn_implementation=None,
    device=None,
    dtype=None,
    trust_remote_code=True,
):
    """
    Load a model and tokenizer with optional quantization and attention config.

    Args:
        model_name: HuggingFace model ID
        quantization: None, "int8", or "int4"
        attn_implementation: None, "flash_attention_2", "sdpa", "eager"
        device: Override device
        dtype: Override dtype
        trust_remote_code: Whether to trust remote code
    """
    device = device or DEVICE
    dtype = dtype or DTYPE

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, token=_TOKEN, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "token": _TOKEN,
        "trust_remote_code": trust_remote_code,
        "device_map": "auto" if device == "cuda" else None,
    }

    if quantization == "int8":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "int4":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = dtype

    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if quantization is None and device == "cuda" and kwargs.get("device_map") is None:
        model = model.to(device)

    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, use_cache=True):
    """Generate text and return output string + number of new tokens."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        do_sample=False,
    )

    new_tokens = outputs.shape[1] - input_len
    text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return text, new_tokens
