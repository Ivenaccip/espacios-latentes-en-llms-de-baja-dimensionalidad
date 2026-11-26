"""Model loading, layer access and environment report (HANDOFF §4.4, §7)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LM:
    """A causal LM with the handful of facts the pipeline needs about it."""

    model_id: str
    model: nn.Module
    tokenizer: object
    blocks: nn.ModuleList
    n_layers: int
    d_model: int
    n_params: int
    device: torch.device
    dtype: torch.dtype
    revision: str | None = None

    def block_for_layer(self, layer: int) -> nn.Module:
        """Module whose output is the residual stream at `layer` (1..n_layers)."""
        if not 1 <= layer <= self.n_layers:
            raise ValueError(f"capa {layer} fuera de 1..{self.n_layers}")
        return self.blocks[layer - 1]


def get_hf_token() -> str | None:
    """HF token from the `HF_TOKEN` environment variable. Never printed."""
    return os.environ.get("HF_TOKEN") or None


def hf_token_from_colab_secrets() -> bool:
    """Copy the Colab secret `HF_TOKEN` into the environment, if there is one.

    Only needed for gated models (Llama, Gemma). Kept out of `get_hf_token`
    because reading a secret can make Colab ask for permission, and notebooks
    that use public models must run with no prompts. Returns True if a token is
    available afterwards.
    """
    if os.environ.get("HF_TOKEN"):
        return True
    try:
        from google.colab import userdata  # type: ignore

        token = userdata.get("HF_TOKEN")
    except Exception:
        return False
    if token:
        os.environ["HF_TOKEN"] = token
    return bool(token)


def pick_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def pick_dtype(dtype: str, device: torch.device) -> torch.dtype:
    """bf16 on GPUs that have it natively, fp16 on older ones (T4), fp32 on CPU."""
    if dtype != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    if device.type != "cuda":
        return torch.float32
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native_bf16 else torch.float16


def find_blocks(model: nn.Module) -> nn.ModuleList:
    """The list of decoder blocks, for the architectures used here."""
    for path in ("model.layers", "model.decoder.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise RuntimeError(f"no encontré los bloques del decoder en {type(model).__name__}")


def load_tokenizer(model_id: str, revision: str | None = None, force_bos: bool = True):
    """Fast tokenizer, left padding, and a BOS-like token on every prompt."""
    from transformers import AutoTokenizer

    from .keys import bos_prefix_for

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, token=get_hf_token())
    if not getattr(tok, "is_fast", False):
        raise RuntimeError(f"{model_id}: hace falta un tokenizer rápido (offsets)")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.latkeys_bos_prefix = bos_prefix_for(tok) if force_bos else ""
    return tok


def load_lm(
    model_id: str,
    revision: str | None = None,
    dtype: str = "auto",
    device: str = "auto",
    **model_kwargs,
) -> LM:
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()  # keeps notebook outputs readable
    dev = pick_device(device)
    dt = pick_dtype(dtype, dev)
    tok = load_tokenizer(model_id, revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dt, token=get_hf_token(), **model_kwargs
    )
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    blocks = find_blocks(model)
    n_layers = int(model.config.num_hidden_layers)
    if len(blocks) != n_layers:
        raise RuntimeError(f"{model_id}: {len(blocks)} bloques pero num_hidden_layers={n_layers}")
    return LM(
        model_id=model_id,
        model=model,
        tokenizer=tok,
        blocks=blocks,
        n_layers=n_layers,
        d_model=int(model.config.hidden_size),
        n_params=sum(p.numel() for p in model.parameters()),
        device=dev,
        dtype=dt,
        revision=revision,
    )


def unload(lm: LM | None) -> None:
    """Free the model's memory (models are used one at a time)."""
    import gc

    if lm is not None:
        lm.model = None
        lm.blocks = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------- environment


def git_commit(root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        commit = out.stdout.strip() or "desconocido"
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except Exception:
        return "desconocido"


def environment_report(verbose: bool = True) -> dict:
    """GPU, VRAM, versions and repo commit; also checks that the GPU really works.

    On Blackwell cards (RTX PRO 6000, RTX 5090) an old PyTorch build loads but
    cannot run kernels, so a small matmul is executed as the actual test.
    """
    import transformers

    info: dict = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_build": torch.version.cuda,
        "commit": git_commit(),
        "gpu": None,
        "vram_gb": None,
        "capability": None,
        "gpu_ok": False,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["vram_gb"] = round(props.total_memory / 2**30, 1)
        info["capability"] = list(torch.cuda.get_device_capability(0))
        try:
            x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            info["gpu_ok"] = bool(torch.isfinite((x @ x).float().sum()).item())
        except Exception as e:  # pragma: no cover - needs a broken GPU setup
            info["gpu_error"] = repr(e)[:300]
    if verbose:
        print(f"GPU:          {info['gpu'] or 'ninguna (CPU)'}")
        print(f"VRAM:         {info['vram_gb']} GB")
        print(f"torch:        {info['torch']}  (CUDA build {info['cuda_build']}, capability {info['capability']})")
        print(f"transformers: {info['transformers']}")
        print(f"commit:       {info['commit']}")
        if info["gpu"] and not info["gpu_ok"]:
            print(
                "\n*** La GPU no pudo ejecutar una multiplicación de matrices. ***\n"
                "En RTX PRO 6000 / RTX 5090 (Blackwell) instala PyTorch >= 2.7 con CUDA 12.8:\n"
                '  pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128\n'
                f"Error: {info.get('gpu_error')}"
            )
        elif info["gpu"]:
            print("Prueba de GPU (matmul): OK")
    return info
