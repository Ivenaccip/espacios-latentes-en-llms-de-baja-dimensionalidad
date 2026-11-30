import numpy as np
import pandas as pd
import pytest

from latkeys.data import (
    FACTS_PATH,
    SPLIT_FRACTIONS,
    SUBJECT_SLOT,
    assign_split,
    build_fewshot_prompts,
    build_prompts,
    choose_swap_partners,
    frequent_answers,
    load_facts,
    load_pairs,
    load_relations,
    generated_answer_shares,
    render,
    subsample_facts,
)
from latkeys.scoring import answers_overlap, is_correct, normalize


@pytest.fixture(scope="module")
def facts():
    return load_facts()


def test_schema_and_size(facts):
    raw = pd.read_parquet(FACTS_PATH)
    assert list(raw.columns) == ["fact_id", "subject", "relation", "answer", "aliases", "popularity"]
    assert raw["fact_id"].is_unique
    assert len(raw) >= 10_000
    assert raw["relation"].nunique() == 16
    assert (raw["subject"].str.strip() == raw["subject"]).all() and (raw["subject"] != "").all()
    assert not raw.duplicated(["subject", "relation"]).any()


def test_answers_are_gradable(facts):
    for answer, aliases in zip(facts["answer"], facts["aliases"]):
        assert aliases[0] == answer
        assert is_correct(" " + answer, aliases)
        assert all(normalize(a) for a in aliases)
        assert len({normalize(a) for a in aliases}) == len(aliases)


def test_no_answer_leaks_from_the_subject(facts):
    leaks = [
        s for s, al in zip(facts["subject"], facts["aliases"])
        if any(f" {normalize(a)} " in f" {normalize(s)} " for a in al)
    ]
    assert leaks == []


def test_relations_config_covers_all_relations(facts):
    rel = load_relations()
    assert set(rel.templates) == set(facts["relation"].unique())
    for name in rel.names():
        for t in (rel.templates[name], rel.paraphrases[name]):
            assert t.count(SUBJECT_SLOT) == 1
        main = rel.templates[name]
        assert main.split(SUBJECT_SLOT)[1].startswith(" "), "tras el sujeto debe venir un espacio"
        assert not main.endswith(" "), "sin espacio final: la respuesta empieza con espacio"
        assert rel.paraphrases[name] != main


def test_render_keeps_the_subject_span():
    p = render("The capital of {subject} is", "Côte d'Ivoire")
    assert p.text == "The capital of Côte d'Ivoire is" and p.subject == "Côte d'Ivoire"
    p = render("{subject} is", "A {weird} name", prefix="Example.\n")
    assert p.subject == "A {weird} name" and p.text.startswith("Example.\nA {weird}")
    with pytest.raises(ValueError):
        render("no slot here", "x")


def test_split_is_by_subject_and_deterministic(facts):
    assert facts.groupby("subject")["split"].nunique().max() == 1
    again = load_facts()
    assert (facts["split"] == again["split"]).all()
    shuffled = facts.sample(frac=1.0, random_state=1)
    assert (shuffled["subject"].map(assign_split) == shuffled["split"]).all()
    # case / accents / punctuation variants of a name land together
    assert assign_split("São Paulo") == assign_split("sao paulo") == assign_split("Sao  Paulo.")


def test_split_fractions(facts):
    frac = facts.drop_duplicates("subject")["split"].value_counts(normalize=True)
    for name, target in SPLIT_FRACTIONS.items():
        assert abs(frac[name] - target) < 0.02
    assert (facts["split"] == "val").sum() >= 1000
    # every relation is present in every split
    assert (facts.groupby("relation")["split"].nunique() == 3).all()


def test_subsample_keeps_subjects_whole_and_is_stable(facts):
    a, b = subsample_facts(facts, 500, seed=0), subsample_facts(facts, 500, seed=0)
    assert a["fact_id"].tolist() == b["fact_id"].tolist()
    assert 500 <= len(a) < 520
    inside = set(a["subject"])
    assert not facts[~facts["fact_id"].isin(a["fact_id"])]["subject"].isin(inside).any()


def test_swap_partners(facts):
    pool = facts[facts["split"] == "val"]
    pairs = choose_swap_partners(pool, seed=0)
    assert pairs.equals(choose_swap_partners(pool.sample(frac=1.0, random_state=3), seed=0))
    by_id = pool.set_index("fact_id")
    x, y = by_id.loc[pairs["fact_id"]], by_id.loc[pairs["partner_id"]]
    assert (x["relation"].to_numpy() == y["relation"].to_numpy()).all()
    assert (x["subject"].to_numpy() != y["subject"].to_numpy()).all()
    assert not any(answers_overlap(a, b) for a, b in zip(x["aliases"], y["aliases"]))
    assert len(pairs) > 0.95 * len(pool)


def test_swap_partners_avoid_default_answers(facts):
    pool = facts[facts["split"] == "test"]
    avoid = {r: [a] for r, a in frequent_answers(facts).items()}
    assert avoid["sport"] == ["association football"] and avoid["country"] == ["United States of America"]
    pairs = choose_swap_partners(pool, seed=0, avoid=avoid)
    by_id = pool.set_index("fact_id")
    y = by_id.loc[pairs["partner_id"]]
    assert not any(answers_overlap(a, avoid[r]) for a, r in zip(y["aliases"], y["relation"]))
    # X keeps every fact, including those whose own answer is the frequent one
    x = by_id.loc[pairs["fact_id"]]
    assert any(answers_overlap(a, avoid[r]) for a, r in zip(x["aliases"], x["relation"]))
    assert len(pairs) > 0.95 * len(pool)
    assert choose_swap_partners(pool, seed=0, avoid={}).equals(choose_swap_partners(pool, seed=0))


def test_several_swap_partners_per_fact(facts):
    pool = facts[(facts["split"] == "val") & facts["relation"].isin(["capital", "sport"])]
    one, three = choose_swap_partners(pool, seed=0), choose_swap_partners(pool, seed=0, k=3)
    assert len(three) == 3 * len(one)
    assert not three.duplicated().any()
    # the first partner of each fact is the one chosen with k=1
    assert three.groupby("fact_id", sort=False).head(1).reset_index(drop=True).equals(one)


def test_generated_answer_shares():
    facts = pd.DataFrame(
        {
            "relation": ["sport"] * 4 + ["capital"] * 2,
            "answer": ["tennis", "association football", "association football", "golf", "Paris", "Rome"],
            "aliases": [["tennis"], ["association football", "soccer"], ["association football", "football"], ["golf"],
                        ["Paris"], ["Rome"]],
        }
    )
    gens = [" tennis, and he", " soccer. He was", " tennis.", " the football team", " a city in", " unknown"]
    # "soccer" and "football" count for the same answer, which ties with tennis
    # at 2 of 4; ties go in alphabetical order. No capital is ever generated.
    assert generated_answer_shares(facts, gens) == {
        "sport": [("association football", 0.5), ("tennis", 0.5)], "capital": [],
    }
    shares = generated_answer_shares(facts, [" Tennis"] * 3 + [" golf"] + [" Rome is"] * 2)
    assert shares == {"sport": [("tennis", 0.75), ("golf", 0.25)], "capital": [("Rome", 1.0)]}


def test_fewshot_prompts(facts):
    rel = load_relations()
    pool = facts[facts["split"] == "fit"]
    q = facts[facts["split"] == "test"].groupby("relation").head(3)
    prompts = build_fewshot_prompts(q, pool, rel, k=3, seed=0)
    plain = build_prompts(q, rel)
    pool_subjects = set(pool["subject"])
    for p, base, subj, aliases, relation in zip(prompts, plain, q["subject"], q["aliases"], q["relation"]):
        assert p.subject == subj and p.text.endswith(base.text)
        shots = [s for s in p.text[: -len(base.text)].split("\n") if s]
        # "color" has 33 facts and a handful of answers: there may be fewer than
        # 3 examples that do not give the answer away, and leaking is worse.
        assert len(shots) == 3 or (relation == "color" and len(shots) <= 3)
        assert not any(is_correct(" " + s.split(" is ")[-1], aliases) for s in shots if " is " in s)
    assert [p.text for p in prompts] == [p.text for p in build_fewshot_prompts(q, pool, rel, k=3, seed=0)]
    assert pool_subjects.isdisjoint(q["subject"])


def test_pairs_config():
    cfg = load_pairs()
    assert set(cfg["pairs"]) == {"P0", "P1", "P2", "P3", "P4", "Ref", "P5", "P6"}
    for spec in cfg["pairs"].values():
        for role in ("donor", "recipient"):
            assert len(cfg["models"][spec[role]]["revision"]) == 40
