"""The last subject token must be found the same way in every tokenizer family.

This is the first source of bugs listed in the handoff: tokenization of the
subject changes between models and with leading spaces.
"""

import numpy as np
import pytest

from conftest import TOKENIZERS, get_tokenizer
from latkeys.data import Prompt, load_facts, load_relations, build_prompts, render
from latkeys.keys import encode

pytestmark = pytest.mark.hub

SUBJECTS = [
    "France",
    "Massac County",
    "Union State Bank, Wisconsin",
    "John Knatchbull, 7th Baron Brabourne",
    "Středočeský kraj",
    "Athīr al-Dīn al-Abharī",
    "2014–15 Premier League of Bosnia and Herzegovina",
    "Ch'uch'u Apachita",
    "Aston Villa F.C.",
    "Scooby-Doo",
    "X",
    "1984",
    "Never 7: The End of Infinity",
    "東京",
]
TEMPLATES = [
    "The capital of {subject} is",
    "The city of {subject} is the capital of",
    "{subject} was directed by",
    "Q: What is {subject}'s occupation?\nA:",
    "Q: What genre is {subject}?\nA:",
    "The capital of {subject}",
]


def _strip(s: str) -> str:
    return s.replace(" ", "").replace("▁", "")


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_last_subject_token(name):
    tok = get_tokenizer(name)
    prompts = [render(t, s) for t in TEMPLATES for s in SUBJECTS]
    enc = encode(tok, prompts)
    assert enc.loc_ok.all()
    for b, p in enumerate(prompts):
        ids = enc.input_ids[b]
        pad = int(len(ids) - enc.n_tokens[b])
        pos = int(enc.subj_pos[b])
        assert pad <= pos < len(ids)
        assert int(enc.n_pre[b]) + int(enc.n_post[b]) == int(enc.n_tokens[b])
        before = tok.decode(ids[pad:pos + 1], skip_special_tokens=True)
        after = tok.decode(ids[pos + 1:], skip_special_tokens=True)
        full = tok.decode(ids[pad:], skip_special_tokens=True)
        assert _strip(full) == _strip(p.text), (name, p.text)
        if enc.loc_clean[b]:
            # Everything up to the located token is exactly the text up to the
            # end of the subject, and nothing of the subject comes after it.
            assert _strip(before) == _strip(p.text[: p.subj_end]), (name, p.text, before)
            assert _strip(after) == _strip(p.text[p.subj_end:]), (name, p.text, after)
        else:
            # A token straddles the boundary (e.g. ".?"): it must still contain
            # the last character of the subject.
            assert _strip(before).startswith(_strip(p.text[: p.subj_end])), (name, p.text, before)
        last_tok = tok.decode(ids[pos:pos + 1])
        assert _strip(last_tok) != "" and _strip(last_tok)[0] in _strip(p.subject), (name, p.text, last_tok)


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_main_templates_are_always_clean_and_methods_agree(name):
    """In the real templates the subject is followed by a space, so its last
    token never merges with what follows, and both location methods agree."""
    tok = get_tokenizer(name)
    facts = load_facts().groupby("relation").head(40)
    prompts = build_prompts(facts, load_relations())
    for i in range(0, len(prompts), 128):
        enc = encode(tok, prompts[i:i + 128])
        assert enc.loc_ok.all() and enc.loc_clean.all()
        assert enc.offsets_agree.all(), name
        assert (enc.n_pre >= 2).all()  # never the first position: BOS comes first


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_every_prompt_starts_with_a_special_token(name):
    tok = get_tokenizer(name)
    enc = encode(tok, [render("{subject} was directed by", "Gravity")])
    first = int(enc.input_ids[0, int(len(enc.input_ids[0]) - enc.n_tokens[0])])
    assert first in set(tok.all_special_ids)
    assert int(enc.n_pre[0]) >= 2


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_padding_does_not_move_the_subject(name):
    tok = get_tokenizer(name)
    short = render("The capital of {subject} is", "France")
    long = render("The capital of {subject} is", "the Democratic Republic of the Congo, in central Africa")
    alone = encode(tok, [short])
    batch = encode(tok, [long, short])
    assert batch.attention_mask[1, 0] == 0  # left padding
    assert int(batch.input_ids[1, batch.subj_pos[1]]) == int(alone.input_ids[0, alone.subj_pos[0]])
    assert int(batch.n_pre[1]) == int(alone.n_pre[0]) and int(batch.n_post[1]) == int(alone.n_post[0])


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_leading_space_variants_point_to_the_same_word(name):
    """Subject right after a space, after a newline and at the very start."""
    tok = get_tokenizer(name)
    prompts = [
        render("The capital of {subject} is", "Germany"),
        render("Q:\n{subject} is", "Germany"),
        render("{subject} is", "Germany"),
        render("({subject}) is", "Germany"),
    ]
    enc = encode(tok, prompts)
    assert enc.loc_ok.all() and enc.loc_clean.all()
    for b in range(len(prompts)):
        piece = tok.decode(enc.input_ids[b, enc.subj_pos[b]:enc.subj_pos[b] + 1])
        assert "Germany".endswith(_strip(piece)) and _strip(piece), (name, piece)


def test_boundary_merge_is_flagged_not_clean():
    """If the subject ends inside a token, the row is located by offsets (the
    token that contains its last character) and flagged as not clean."""
    tok = get_tokenizer("qwen2.5")
    text = "The capital of France is"
    whole = encode(tok, [Prompt(text, 15, 21)])  # "France"
    cut = encode(tok, [Prompt(text, 15, 19)])  # "Fran", inside the token " France"
    assert whole.loc_ok[0] and whole.loc_clean[0]
    assert cut.loc_ok[0] and not cut.loc_clean[0] and not cut.offsets_agree[0]
    assert int(cut.subj_pos[0]) == int(whole.subj_pos[0])


@pytest.mark.parametrize("name", list(TOKENIZERS))
def test_answer_tokens_follow_the_prompt_tokens(name):
    """`answer_logprobs` scores the last tokens of "prompt + ' ' + answer": the
    prompt must tokenize the same with and without the answer appended."""
    tok = get_tokenizer(name)
    facts = load_facts().groupby("relation").head(25)
    rel = load_relations()
    bos = tok.latkeys_bos_prefix
    for kind in ("template", "paraphrase"):
        prompts = build_prompts(facts, rel, kind)
        alone = tok([bos + p.text for p in prompts])["input_ids"]
        full = tok([bos + p.text + " " + a for p, a in zip(prompts, facts["answer"])])["input_ids"]
        for a, f, p in zip(alone, full, prompts):
            assert f[: len(a)] == a and len(f) > len(a), (name, p.text)
