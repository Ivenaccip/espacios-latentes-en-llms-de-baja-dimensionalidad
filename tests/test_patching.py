"""Reading and patching keys on a real small model (Qwen2.5-0.5B, CPU)."""

import numpy as np
import pytest
import torch

from latkeys.data import render
from latkeys.keys import encode, get_keys
from latkeys.patching import answer_logprobs, run_base, run_with_patched_key

pytestmark = [pytest.mark.hub, pytest.mark.slow]

T = "The capital of {subject} is"


def _n_hooks(lm):
    # transformers installs its own hooks on the blocks (output capture), so only
    # the change in the count says whether ours were removed.
    return [len(b._forward_hooks) for b in lm.blocks]
COUNTRIES = ["France", "Germany", "Japan", "the Democratic Republic of the Congo", "Peru", "Egypt"]


def _prompts(template=T, subjects=COUNTRIES):
    return [render(template, s) for s in subjects]


def test_get_keys_matches_hidden_states(tiny_lm):
    """Layer l is `hidden_states[l]`: the residual stream after l blocks."""
    prompts = _prompts()
    layers = [1, 6, 12, tiny_lm.n_layers]
    out = get_keys(tiny_lm, prompts, layers, batch_size=4, verbose=False)
    assert out.keys.shape == (len(prompts), len(layers), tiny_lm.d_model) and out.keys.dtype == np.float16
    for i, p in enumerate(prompts):
        enc = encode(tiny_lm.tokenizer, [p])
        with torch.no_grad():
            hs = tiny_lm.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True).hidden_states
        for j, l in enumerate(layers[:-1]):  # the last hidden state has the final norm applied
            ref = hs[l][0, enc.subj_pos[0]].numpy()
            np.testing.assert_allclose(out.keys[i, j].astype(np.float32), ref, rtol=2e-2, atol=2e-2)
    assert out.loc_ok.all() and out.loc_clean.all() and out.offsets_agree.all()


def test_get_keys_exits_early_and_cleans_up(tiny_lm):
    before = _n_hooks(tiny_lm)
    calls = []
    h = tiny_lm.blocks[5].register_forward_hook(lambda *a: calls.append(1))
    try:
        get_keys(tiny_lm, _prompts(), 3, verbose=False)
        assert calls == []  # block 6 never ran
        get_keys(tiny_lm, _prompts(), 6, batch_size=64, verbose=False)
        assert calls == [1]
    finally:
        h.remove()
    assert _n_hooks(tiny_lm) == before


def test_keys_do_not_depend_on_batching(tiny_lm):
    prompts = _prompts()
    a = get_keys(tiny_lm, prompts, [8], batch_size=1, verbose=False).keys.astype(np.float32)
    b = get_keys(tiny_lm, prompts, [8], batch_size=6, verbose=False).keys.astype(np.float32)
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    assert cos.min() > 0.9999


def test_identity_patch_reproduces_the_base_run(tiny_lm):
    prompts = _prompts()
    before = _n_hooks(tiny_lm)
    base = run_base(tiny_lm, prompts, batch_size=3, verbose=False)
    for layer in (3, 9):
        own = get_keys(tiny_lm, prompts, layer, verbose=False).keys[:, 0].astype(np.float32)
        patched = run_with_patched_key(tiny_lm, prompts, layer, own, batch_size=3, verbose=False)
        assert patched.text == base.text
        np.testing.assert_allclose(patched.p1, base.p1, atol=5e-3)
    assert _n_hooks(tiny_lm) == before


def test_swap_is_exact_when_the_subject_is_the_last_token(tiny_lm):
    """With the subject as the last prompt token, the next-token distribution
    depends only on the patched state and on a prefix shared by X and Y. So X
    patched with Y's own key must predict exactly what Y predicts.

    (Later tokens may differ: below the patched layer the subject position still
    holds X's states, and the following tokens attend to them.)"""
    template = "The capital of {subject}"
    x, y = [render(template, "France")], [render(template, "Germany")]
    gy = run_base(tiny_lm, y, verbose=False)
    gx = run_base(tiny_lm, x, verbose=False)
    assert abs(gx.p1[0] - gy.p1[0]) > 1e-3 or gx.first_token[0] != gy.first_token[0]
    for layer in (2, 7, 15):
        ky = get_keys(tiny_lm, y, layer, verbose=False).keys[:, 0].astype(np.float32)
        gxy = run_with_patched_key(tiny_lm, x, layer, ky, verbose=False)
        assert gxy.first_token[0] == gy.first_token[0]
        np.testing.assert_allclose(gxy.p1, gy.p1, atol=5e-3)
        np.testing.assert_allclose(gxy.p2, gy.p2, atol=5e-3)
        np.testing.assert_allclose(gxy.entropy, gy.entropy, atol=5e-2)


def test_swap_changes_the_answer_and_stays_in_its_row(tiny_lm):
    """The paper's example: the key of another country flips the capital."""
    prompts = _prompts(subjects=["France", "Germany", "Peru", "Egypt"])
    base = run_base(tiny_lm, prompts, verbose=False)
    assert base.text[0].strip().startswith("Paris") and base.text[1].strip().startswith("Berlin")
    layer = 6
    own = get_keys(tiny_lm, prompts, layer, verbose=False).keys[:, 0].astype(np.float32)
    swapped = own.copy()
    swapped[0], swapped[1] = own[1], own[0]  # France <-> Germany, the others keep their own key
    out = run_with_patched_key(tiny_lm, prompts, layer, swapped, verbose=False)
    assert out.text[0].strip().startswith("Berlin") and out.text[1].strip().startswith("Paris")
    assert out.text[2:] == base.text[2:]


def test_generation_is_cut_at_eight_tokens_and_reports_first_token_stats(tiny_lm):
    prompts = _prompts()
    out = run_base(tiny_lm, prompts, batch_size=2, verbose=False)
    tok = tiny_lm.tokenizer
    for text, first in zip(out.text, out.first_token):
        assert 0 < len(tok(text)["input_ids"]) <= 8
        assert text.startswith(tok.decode([int(first)]))
    assert ((out.p1 >= out.p2) & (out.p2 > 0) & (out.p1 <= 1)).all()
    assert (out.entropy > 0).all()
    assert (out.n_post == 1).all()  # only " is" after the subject
    short = run_base(tiny_lm, prompts[:2], max_new_tokens=2, verbose=False)
    assert all(len(tok(t)["input_ids"]) <= 2 for t in short.text)


def test_answer_logprobs(tiny_lm):
    prompts = _prompts(subjects=["France", "France", "Japan", "Japan"])
    lp = answer_logprobs(tiny_lm, prompts, ["Paris", "Tokyo", "Tokyo", "Paris"], batch_size=4, verbose=False)
    assert lp[0] > lp[1] and lp[2] > lp[3] and (lp < 0).all()
    # manual check, single sequence, multi-token answer
    p, ans = render(T, "the United Kingdom"), "London, England"
    tok = tiny_lm.tokenizer
    bos = tok.latkeys_bos_prefix
    ids_p = tok(bos + p.text)["input_ids"]
    ids = tok(bos + p.text + " " + ans, return_tensors="pt")["input_ids"]
    assert ids[0, : len(ids_p)].tolist() == ids_p
    with torch.no_grad():
        logp = torch.log_softmax(tiny_lm.model(input_ids=ids).logits[0].float(), -1)
    ref = sum(logp[t - 1, ids[0, t]].item() for t in range(len(ids_p), ids.shape[1]))
    got = answer_logprobs(tiny_lm, [p, prompts[0]], [ans, "Paris"], verbose=False)
    assert got[0] == pytest.approx(ref, abs=2e-2) and got[1] == pytest.approx(lp[0], abs=2e-2)


def test_answer_logprobs_with_patch(tiny_lm):
    """Patching in Germany's key makes "Berlin" likelier than "Paris" for France."""
    x, y = render(T, "France"), render(T, "Germany")
    ky = get_keys(tiny_lm, [y], 6, verbose=False).keys[:, 0].astype(np.float32)
    keys = np.repeat(ky, 2, axis=0)
    plain = answer_logprobs(tiny_lm, [x, x], ["Paris", "Berlin"], verbose=False)
    patched = answer_logprobs(tiny_lm, [x, x], ["Paris", "Berlin"], 6, keys, verbose=False)
    assert plain[0] > plain[1] and patched[1] > patched[0]


def test_argument_validation(tiny_lm):
    prompts = _prompts()
    with pytest.raises(ValueError):
        run_with_patched_key(tiny_lm, prompts, 3, None, verbose=False)
    with pytest.raises(ValueError):
        run_with_patched_key(tiny_lm, prompts, 3, np.zeros((2, tiny_lm.d_model)), verbose=False)
    with pytest.raises(ValueError):
        tiny_lm.block_for_layer(0)
