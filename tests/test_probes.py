"""Hito 5 probes: candidates for the ranking test, the dark-memory rule and the runner's plan."""

import pandas as pd

from latkeys import run_h5
from latkeys.data import load_facts, load_pairs
from latkeys.probes import MAX_CANDIDATES, probe_summary, ranking_candidates
from latkeys.scoring import answers_overlap


def test_ranking_candidates():
    facts = load_facts()
    rows = facts[facts["split"] == "test"].groupby("relation").head(4)
    cands = ranking_candidates(facts, rows)
    assert cands == ranking_candidates(facts, rows)  # deterministic
    for c, answer, aliases, rel in zip(cands, rows["answer"], rows["aliases"], rows["relation"]):
        assert c[0] == answer and 2 <= len(c) <= MAX_CANDIDATES
        assert len(set(c)) == len(c)
        # no other candidate could be graded as the correct answer
        assert not any(answers_overlap([x], list(aliases)) for x in c[1:])
        assert set(c[1:]) <= set(facts.loc[facts["relation"] == rel, "answer"])
    # "color" has 5 answers in the whole dataset: fewer candidates, never padded
    color = [c for c, rel in zip(cands, rows["relation"]) if rel == "color"]
    assert color and all(len(c) <= 5 for c in color)


def test_dark_memory_rule_and_summary():
    df = pd.DataFrame(
        {
            "base_correct": [True, False, False, False, False],
            "base_generation": ["a", "b", "c", "d", "e"],
            "rerun_generation": ["a", "b", "x", "d", "e"],
            "rerun_correct": [True, False, True, False, False],
            "paraphrase_correct": [True, True, False, False, False],
            "fewshot_correct": [False, False, False, True, False],
            "rank_first": [True, False, False, False, False],
        }
    )
    df["dark_memory"] = ~df["base_correct"] & (df["fewshot_correct"] | df["paraphrase_correct"] | df["rank_first"])
    assert df["dark_memory"].tolist() == [False, True, False, True, False]  # a base hit is never one
    text = probe_summary(df, "org/model")
    assert "memorias oscuras: 50.0% (2/4)" in text
    assert "fallo -> acierto por ruido numérico: 25.0% (1/4)" in text
    assert "generaciones idénticas a las etiquetas: 80.0%" in text
    assert "3-shot      exactitud 20.0% | rescata 25.0% (1/4) de los fallos | daña 100.0% (1/1) de los aciertos" in text


def test_plan_downloads_each_model_once_and_fits_on_disk():
    pairs = load_pairs()
    steps = [run_h5.models_of_step(s, pairs) for s in run_h5.PLAN]
    # never more than two models on disk at once
    for i in range(len(steps)):
        on_disk = {m for m in {m for s in steps for m in s}
                   if min(j for j, s in enumerate(steps) if m in s) <= i <= max(j for j, s in enumerate(steps) if m in s)}
        assert len(on_disk) <= 2, (i, on_disk)
    assert [s for s in run_h5.PLAN if s[0] == "pair"] == [("pair", "P5"), ("pair", "P6")]
    for kind, name in run_h5.PLAN:
        if kind == "pair":
            assert pairs["pairs"][name]["recipient"] == "Qwen/Qwen2.5-14B"


def test_runner_skips_blocked_steps_and_keeps_going(monkeypatch, tmp_path):
    monkeypatch.setattr(run_h5, "check_access", lambda mid, rev: "sin licencia" if "gemma" in mid else None)
    ran = []
    monkeypatch.setattr(run_h5, "probe_recipient", lambda name, **kw: ran.append(("probe", name)))

    def fake_pair(cfg):
        if cfg.pair == "P5":
            raise RuntimeError("boom")
        ran.append(("pair", cfg.pair))

    monkeypatch.setattr(run_h5, "run_all", fake_pair)
    status = run_h5.run_plan(list(run_h5.PLAN), purge=False, hito="h5", results_root=str(tmp_path))
    assert ("probe", "google/gemma-2-9b") not in ran and ("pair", "P6") in ran
    assert not status["sondas google/gemma-2-9b"]["ok"] and not status["pareja P5"]["ok"]
    assert status["pareja P6"]["ok"] and status["sondas Qwen/Qwen2.5-14B"]["ok"]
    archives = run_h5.write_report(status, "h5", str(tmp_path))
    assert "pareja P5: NO corrió - RuntimeError: boom" in (tmp_path / "h5" / "summary_all.txt").read_text()
    assert archives == []  # nothing was written by the fakes
