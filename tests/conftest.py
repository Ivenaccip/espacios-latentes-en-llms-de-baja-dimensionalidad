"""Shared fixtures.

Tests marked `hub` need tokenizer files (and `slow` ones a small model) from
Hugging Face; they are skipped when neither the network nor a cache has them.
"""

import os

import pytest

# Tokenizers of every family in configs/pairs.yaml. Gated repos are replaced by
# ungated mirrors that ship the same tokenizer files.
TOKENIZERS = {
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "granite-3.1": "ibm-granite/granite-3.1-2b-base",
    "mistral-v0.3": "mistralai/Mistral-7B-v0.3",
    "llama-3.2": "unsloth/Llama-3.2-3B",
    "llama-3.1": "unsloth/Meta-Llama-3.1-8B",
    "gemma-2": "unsloth/gemma-2-9b",
}
TINY_MODEL = "Qwen/Qwen2.5-0.5B"

_cache: dict = {}


def get_tokenizer(name: str):
    if name not in _cache:
        from latkeys.models import load_tokenizer

        try:
            _cache[name] = load_tokenizer(TOKENIZERS[name])
        except Exception as e:  # no network and not cached
            _cache[name] = e
    if isinstance(_cache[name], Exception):
        pytest.skip(f"tokenizer {name} no disponible: {type(_cache[name]).__name__}")
    return _cache[name]


@pytest.fixture(scope="session")
def tiny_lm():
    """Qwen2.5-0.5B on CPU in float32 (about 1 GB)."""
    if os.environ.get("LATKEYS_SKIP_SLOW") == "1":
        pytest.skip("LATKEYS_SKIP_SLOW=1")
    import torch

    from latkeys.models import load_lm

    torch.manual_seed(0)
    try:
        return load_lm(TINY_MODEL, dtype="fp32", device="cpu")
    except Exception as e:
        pytest.skip(f"modelo {TINY_MODEL} no disponible: {type(e).__name__}")
