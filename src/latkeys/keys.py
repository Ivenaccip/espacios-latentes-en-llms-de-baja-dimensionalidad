"""Locate the last subject token and read keys from the residual stream.

The "key" of a fact is the hidden state at the last token of the subject
(HANDOFF §1). Layer l means the residual stream after l blocks.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .data import Prompt
from .models import LM

# ------------------------------------------------------------------ tokenizing


@dataclass
class Encoded:
    """A left-padded batch plus where the subject ends in each row."""

    input_ids: torch.Tensor  # (B, T)
    attention_mask: torch.Tensor  # (B, T)
    subj_pos: torch.Tensor  # (B,) index of the last subject token in the padded row
    n_tokens: np.ndarray  # (B,) real tokens, special tokens included
    n_pre: np.ndarray  # (B,) real tokens up to and including the last subject token
    n_post: np.ndarray  # (B,) real tokens after the subject
    loc_ok: np.ndarray  # (B,) the subject was located
    loc_clean: np.ndarray  # (B,) and its last token contains nothing but subject text
    offsets_agree: np.ndarray  # (B,) the offsets method and the prefix method agree


def _last_token_by_offsets(offsets: np.ndarray, mask: np.ndarray, start: int, end: int) -> int:
    """Last real token whose character span overlaps [start, end); -1 if none."""
    hit = (mask == 1) & (offsets[:, 0] < end) & (offsets[:, 1] > start)
    idx = np.flatnonzero(hit)
    return int(idx[-1]) if len(idx) else -1


def bos_prefix_for(tokenizer) -> str:
    """Text to prepend so that every prompt starts with a BOS-like token.

    Some tokenizers (Qwen, Granite) do not add BOS. Without it the first word of
    the prompt sits at position 0, whose hidden state is atypical (it acts as an
    attention sink); a one-token subject at the start would have that state as
    its key. Prepending BOS (or EOS, which is the document separator of those
    models) makes all tokenizers behave alike. Returns "" if BOS is already added.
    """
    ids = tokenizer("a")["input_ids"]
    if ids and ids[0] in set(tokenizer.all_special_ids):
        return ""
    return tokenizer.bos_token or tokenizer.eos_token or ""


def _with_bos(tokenizer, prompts: Sequence[Prompt]) -> list[Prompt]:
    bos = getattr(tokenizer, "latkeys_bos_prefix", "")
    if not bos:
        return list(prompts)
    k = len(bos)
    return [Prompt(bos + p.text, p.subj_start + k, p.subj_end + k) for p in prompts]


def encode(tokenizer, prompts: Sequence[Prompt]) -> Encoded:
    """Tokenize prompts (left padding) and locate the last subject token.

    If the tokenizer carries `latkeys_bos_prefix` (set by `load_tokenizer`), that
    text is prepended to every prompt; see `bos_prefix_for`.

    Two independent methods are used and compared:

    * offsets: the last token whose character span overlaps the subject
      (`return_offsets_mapping`). Works even if a token straddles the boundary.
    * prefix: tokenize the text up to the end of the subject and count tokens.
      Exact whenever those tokens are a prefix of the full tokenization.

    They agree for well-behaved tokenizers. If they disagree, the prefix method
    wins when its check passes (it does not depend on offsets being right);
    otherwise the offsets method is used and the row is marked not clean.
    """
    if tokenizer.padding_side != "left":
        raise ValueError("el tokenizer debe usar padding por la izquierda")
    prompts = _with_bos(tokenizer, prompts)
    texts = [p.text for p in prompts]
    enc = tokenizer(texts, return_offsets_mapping=True, padding=True, return_tensors="pt")
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    offsets = enc["offset_mapping"].numpy()
    mask_np = mask.numpy()
    B, T = ids.shape
    n_tokens = mask_np.sum(1)
    pad = T - n_tokens

    prefix_ids = tokenizer([p.text[: p.subj_end] for p in prompts])["input_ids"]

    subj_pos = np.zeros(B, dtype=np.int64)
    loc_ok = np.zeros(B, dtype=bool)
    loc_clean = np.zeros(B, dtype=bool)
    agree = np.zeros(B, dtype=bool)
    for b, p in enumerate(prompts):
        by_off = _last_token_by_offsets(offsets[b], mask_np[b], p.subj_start, p.subj_end)
        row = ids[b, pad[b]:].tolist()
        pre = prefix_ids[b]
        prefix_ok = 0 < len(pre) <= len(row) and row[: len(pre)] == pre
        by_pre = int(pad[b] + len(pre) - 1) if prefix_ok else -1
        agree[b] = by_off >= 0 and by_off == by_pre
        if prefix_ok:
            subj_pos[b], loc_ok[b], loc_clean[b] = by_pre, True, True
        elif by_off >= 0:
            subj_pos[b], loc_ok[b] = by_off, True
        else:
            subj_pos[b] = T - 1
    n_pre = subj_pos - pad + 1
    return Encoded(
        input_ids=ids,
        attention_mask=mask,
        subj_pos=torch.from_numpy(subj_pos),
        n_tokens=n_tokens,
        n_pre=n_pre,
        n_post=n_tokens - n_pre,
        loc_ok=loc_ok,
        loc_clean=loc_clean,
        offsets_agree=agree,
    )


def token_lengths(tokenizer, prompts: Sequence[Prompt]) -> np.ndarray:
    """Number of real tokens of each prompt, as `encode` will see it."""
    texts = [p.text for p in _with_bos(tokenizer, prompts)]
    return np.array([len(x) for x in tokenizer(texts)["input_ids"]])


def length_sorted_batches(lengths: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Batches of similar length, longest first (an OOM shows up immediately)."""
    order = np.argsort(-lengths, kind="stable")
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


class Eta:
    """Prints a duration estimate after ~1% of the work, then sparse progress."""

    def __init__(self, total: int, desc: str, verbose: bool = True):
        self.total, self.desc, self.verbose = total, desc, verbose
        self.done = 0
        self.t0 = time.time()
        self._estimated = False
        self._next_report = 0.25

    def update(self, n: int) -> None:
        self.done += n
        if not self.verbose or self.total == 0:
            return
        elapsed = time.time() - self.t0
        frac = self.done / self.total
        if not self._estimated and frac >= 0.01:
            self._estimated = True
            print(
                f"[{self.desc}] estimación con el {100 * frac:.1f}% de los datos: "
                f"~{elapsed / frac / 60:.1f} min en total ({self.total} elementos)",
                flush=True,
            )
        if frac >= self._next_report and self.done < self.total:
            self._next_report += 0.25
            print(f"[{self.desc}] {100 * frac:.0f}% en {elapsed / 60:.1f} min", flush=True)
        if self.done >= self.total:
            print(f"[{self.desc}] listo: {self.total} elementos en {elapsed / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- reading keys


class _StopForward(Exception):
    pass


@dataclass
class KeysOut:
    keys: np.ndarray  # (N, n_layers, d) float16
    layers: list[int]
    n_pre: np.ndarray
    n_post: np.ndarray
    loc_ok: np.ndarray
    loc_clean: np.ndarray
    offsets_agree: np.ndarray


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def to_float16(x: np.ndarray) -> np.ndarray:
    """Cast to float16, refusing to silently overflow."""
    out = x.astype(np.float16)
    if not np.isfinite(out).all():
        raise FloatingPointError("activaciones no finitas al pasar a float16")
    return out


@torch.no_grad()
def get_keys(
    lm: LM,
    prompts: Sequence[Prompt],
    layer: int | Sequence[int],
    batch_size: int = 32,
    desc: str = "llaves",
    verbose: bool = True,
) -> KeysOut:
    """Residual-stream state at the last subject token, for one or more layers.

    The forward pass stops right after the highest requested layer (early exit),
    so reading keys at 50% depth costs half a forward pass.
    """
    layers = [layer] if isinstance(layer, int) else list(layer)
    top = max(layers)
    N = len(prompts)
    keys = np.zeros((N, len(layers), lm.d_model), dtype=np.float16)
    meta = {k: np.zeros(N, dtype=np.int64) for k in ("n_pre", "n_post")}
    flags = {k: np.zeros(N, dtype=bool) for k in ("loc_ok", "loc_clean", "offsets_agree")}

    captured: dict[int, torch.Tensor] = {}
    state: dict = {}

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            h = _hidden(output)
            captured[layer_idx] = h[state["rows"], state["pos"]].float().cpu()
            if layer_idx == top:
                raise _StopForward

        return hook

    handles = [lm.block_for_layer(l).register_forward_hook(make_hook(l)) for l in layers]
    eta = Eta(N, desc, verbose)
    try:
        for idx in length_sorted_batches(token_lengths(lm.tokenizer, prompts), batch_size):
            enc = encode(lm.tokenizer, [prompts[i] for i in idx])
            state["rows"] = torch.arange(len(idx), device=lm.device)
            state["pos"] = enc.subj_pos.to(lm.device)
            captured.clear()
            try:
                lm.model(
                    input_ids=enc.input_ids.to(lm.device),
                    attention_mask=enc.attention_mask.to(lm.device),
                    use_cache=False,
                )
            except _StopForward:
                pass
            for j, l in enumerate(layers):
                keys[idx, j] = to_float16(captured[l].numpy())
            meta["n_pre"][idx], meta["n_post"][idx] = enc.n_pre, enc.n_post
            flags["loc_ok"][idx] = enc.loc_ok
            flags["loc_clean"][idx] = enc.loc_clean
            flags["offsets_agree"][idx] = enc.offsets_agree
            eta.update(len(idx))
    finally:
        for h in handles:
            h.remove()
    return KeysOut(keys=keys, layers=layers, **meta, **flags)
