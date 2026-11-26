"""Run a model with the key at the last subject token replaced (HANDOFF §5).

`run_with_patched_key(lm, prompts, layer, new_keys)` substitutes the residual
stream at layer `layer`, at the last subject token of each prompt, and decodes
greedily. With `layer=None` it is a plain run. The patch is applied on the full
prompt pass only; the following decoding steps reuse the KV cache, which already
carries the effect of the patched state.

First version (HANDOFF §5, step 5): the whole forward pass is recomputed with
the patch. The extra cost of the real system is computed analytically (cost.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from .data import Prompt
from .keys import Eta, _hidden, encode, length_sorted_batches, token_lengths
from .models import LM

MAX_NEW_TOKENS = 8


@dataclass
class GenOut:
    text: list[str]  # decoded continuation, cut at EOS
    first_token: np.ndarray  # (N,) id of the first generated token
    p1: np.ndarray  # (N,) probability of the first generated token (top-1)
    p2: np.ndarray  # (N,) probability of the runner-up
    entropy: np.ndarray  # (N,) entropy (nats) of the first-token distribution
    n_pre: np.ndarray
    n_post: np.ndarray
    loc_ok: np.ndarray


@contextmanager
def _patch_hook(lm: LM, layer: int | None, state: dict):
    """Forward hook that overwrites the hidden state at (row, state['pos'])."""
    if layer is None:
        yield
        return

    def hook(_module, _inputs, output):
        h = _hidden(output)
        if h.shape[1] < state["prompt_len"]:
            return None  # cached decoding step: nothing to patch
        h = h.clone()
        h[state["rows"], state["pos"]] = state["keys"].to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = lm.block_for_layer(layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _set_patch_state(lm: LM, state: dict, enc, keys: np.ndarray | None) -> None:
    state["prompt_len"] = enc.input_ids.shape[1]
    state["rows"] = torch.arange(enc.input_ids.shape[0], device=lm.device)
    state["pos"] = enc.subj_pos.to(lm.device)
    if keys is not None:
        state["keys"] = torch.as_tensor(np.asarray(keys, dtype=np.float32), device=lm.device)


def _generation_config(lm: LM, max_new_tokens: int):
    from transformers import GenerationConfig

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=lm.tokenizer.pad_token_id,
        eos_token_id=lm.tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )


def _decode(lm: LM, new_tokens: torch.Tensor) -> list[str]:
    eos = lm.tokenizer.eos_token_id
    out = []
    for row in new_tokens.tolist():
        if eos in row:
            row = row[: row.index(eos)]
        out.append(lm.tokenizer.decode(row, skip_special_tokens=True))
    return out


@torch.no_grad()
def run_with_patched_key(
    lm: LM,
    prompts: Sequence[Prompt],
    layer: int | None = None,
    new_keys: np.ndarray | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = 32,
    desc: str = "generación",
    verbose: bool = True,
) -> GenOut:
    """Greedy decoding with the key of each prompt replaced by `new_keys[i]`.

    new_keys: (N, d_model), one key per prompt, in the recipient's space.
    """
    N = len(prompts)
    if (layer is None) != (new_keys is None):
        raise ValueError("layer y new_keys van juntos")
    if new_keys is not None and len(new_keys) != N:
        raise ValueError("hace falta una llave por prompt")

    text = [""] * N
    first = np.zeros(N, dtype=np.int64)
    stats = {k: np.zeros(N, dtype=np.float32) for k in ("p1", "p2", "entropy")}
    meta = {k: np.zeros(N, dtype=np.int64) for k in ("n_pre", "n_post")}
    loc_ok = np.zeros(N, dtype=bool)
    gen_cfg = _generation_config(lm, max_new_tokens)
    state: dict = {}
    eta = Eta(N, desc, verbose)

    with _patch_hook(lm, layer, state):
        for idx in length_sorted_batches(token_lengths(lm.tokenizer, prompts), batch_size):
            enc = encode(lm.tokenizer, [prompts[i] for i in idx])
            _set_patch_state(lm, state, enc, None if new_keys is None else new_keys[idx])
            out = lm.model.generate(
                input_ids=enc.input_ids.to(lm.device),
                attention_mask=enc.attention_mask.to(lm.device),
                generation_config=gen_cfg,
            )
            T = enc.input_ids.shape[1]
            for i, t in zip(idx, _decode(lm, out.sequences[:, T:].cpu())):
                text[i] = t
            logp = torch.log_softmax(out.logits[0].float(), dim=-1)
            top2 = logp.topk(2, dim=-1)
            first[idx] = top2.indices[:, 0].cpu().numpy()
            stats["p1"][idx] = top2.values[:, 0].exp().cpu().numpy()
            stats["p2"][idx] = top2.values[:, 1].exp().cpu().numpy()
            stats["entropy"][idx] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
            meta["n_pre"][idx], meta["n_post"][idx] = enc.n_pre, enc.n_post
            loc_ok[idx] = enc.loc_ok
            eta.update(len(idx))
    return GenOut(text=text, first_token=first, **stats, **meta, loc_ok=loc_ok)


def run_base(lm: LM, prompts: Sequence[Prompt], **kwargs) -> GenOut:
    """Plain greedy decoding, no intervention."""
    return run_with_patched_key(lm, prompts, None, None, **kwargs)


@torch.no_grad()
def answer_logprobs(
    lm: LM,
    prompts: Sequence[Prompt],
    answers: Sequence[str],
    layer: int | None = None,
    new_keys: np.ndarray | None = None,
    batch_size: int = 32,
    desc: str = "log-prob",
    verbose: bool = True,
) -> np.ndarray:
    """Log-probability of the full answer, teacher-forced: log p(" answer" | prompt).

    Optionally with a patched key. Used by the ranking test for dark memories.
    """
    N = len(prompts)
    tok = lm.tokenizer
    full = [Prompt(p.text + " " + a, p.subj_start, p.subj_end) for p, a in zip(prompts, answers)]
    n_prompt = token_lengths(tok, prompts)
    n_full = token_lengths(tok, full)
    n_ans = n_full - n_prompt
    if (n_ans <= 0).any():
        raise ValueError("hay respuestas que no agregan tokens")

    out = np.zeros(N, dtype=np.float32)
    state: dict = {}
    eta = Eta(N, desc, verbose)
    with _patch_hook(lm, layer, state):
        for idx in length_sorted_batches(n_full, batch_size):
            enc = encode(tok, [full[i] for i in idx])
            _set_patch_state(lm, state, enc, None if new_keys is None else new_keys[idx])
            ids = enc.input_ids.to(lm.device)
            logits = lm.model(
                input_ids=ids, attention_mask=enc.attention_mask.to(lm.device), use_cache=False
            ).logits
            A = int(n_ans[idx].max())
            # Position t predicts token t+1; the answer is the last n_ans tokens.
            logp = torch.log_softmax(logits[:, -(A + 1):-1].float(), dim=-1)
            tgt = ids[:, -A:]
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, A)
            keep = torch.arange(A, device=lm.device)[None, :] >= (
                A - torch.as_tensor(n_ans[idx], device=lm.device)[:, None]
            )
            out[idx] = (tok_lp * keep).sum(-1).cpu().numpy()
            eta.update(len(idx))
    return out
