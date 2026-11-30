"""Recipient-only probes of Hito 5 (no donor involved).

For every `test` question of one model:

- `rerun`: the unpatched run repeated in test-only batches. Compared with the
  labels (same model, other batch composition) it measures how many answers
  flip by numerical noise alone.
- `paraphrase` and `fewshot`: the two competitors that need no donor. Each
  costs one extra pass of the recipient.
- `rank`: position of the correct answer among up to 50 answers of the same
  relation, ordered by the log-probability of the full answer.

A failure is a *dark memory* when it passes at least one of: 3-shot correct,
paraphrase correct, rank 1 (the three tests of the article, HANDOFF §6).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _stable_int, build_fewshot_prompts, build_prompts
from .models import LM, unload
from .patching import answer_logprobs, run_base
from .pipeline import Experiment, RunConfig
from .scoring import answers_overlap, is_correct, normalize

MAX_CANDIDATES = 50
FEWSHOT_K = 3


def ranking_candidates(facts: pd.DataFrame, rows: pd.DataFrame, max_candidates: int = MAX_CANDIDATES, seed: int = 0) -> list[list[str]]:
    """For each fact in `rows`: its answer first, then other answers of the relation.

    The others are distinct answers of the same relation in `facts` that cannot
    be confused with the correct one, chosen deterministically per fact.
    """
    by_rel: dict[str, list[str]] = {}
    for rel, g in facts.groupby("relation", sort=True):
        seen: dict[str, str] = {}
        for a in g["answer"]:
            seen.setdefault(normalize(a), a)
        by_rel[rel] = [seen[k] for k in sorted(seen)]
    out = []
    for fact_id, rel, answer, aliases in zip(rows["fact_id"], rows["relation"], rows["answer"], rows["aliases"]):
        pool = by_rel[rel]
        rng = np.random.default_rng(_stable_int(f"rank:{seed}:{fact_id}"))
        others = []
        for j in rng.permutation(len(pool)):
            cand = pool[int(j)]
            if answers_overlap([cand], list(aliases)):
                continue
            others.append(cand)
            if len(others) == max_candidates - 1:
                break
        out.append([answer, *others])
    return out


def rank_of_answer(lm: LM, prompts, candidates: list[list[str]], batch_size: int, verbose: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Rank of the first candidate (the correct answer) by full-answer log-prob.

    Returns (rank starting at 1, log-prob of the correct answer, best candidate).
    """
    flat_p = [p for p, c in zip(prompts, candidates) for _ in c]
    flat_a = [a for c in candidates for a in c]
    lp = answer_logprobs(lm, flat_p, flat_a, batch_size=batch_size, desc="ranking de candidatas", verbose=verbose)
    rank, lp_true, best = np.zeros(len(prompts), dtype=np.int64), np.zeros(len(prompts), dtype=np.float32), []
    at = 0
    for i, c in enumerate(candidates):
        block = lp[at:at + len(c)]
        at += len(c)
        rank[i] = 1 + int((block[1:] > block[0]).sum())
        lp_true[i] = block[0]
        best.append(c[int(np.argmax(block))])
    return rank, lp_true, best


def probe_recipient(model_id: str, hito: str = "h5", verbose: bool = True, **cfg_kwargs) -> pd.DataFrame:
    """Run every probe for one model and write `results/<hito>/probes/<model>/probes.parquet`.

    Each stage is cached next to the model's labels, so a dropped session
    resumes at the next stage.
    """
    name = model_id.split("/")[-1]
    cfg = RunConfig(
        pair="P1", hito=hito, donor=model_id, recipient=model_id, rescue=False,
        results_subdir=f"{hito}/probes/{name}", **cfg_kwargs,
    )
    exp = Experiment(cfg, verbose)
    exp.spec = {"kind": "probe", "model": model_id, "note": "sin donante; `pair` es solo un marcador"}
    t_start = time.time()
    lm = exp.load("recipient")
    labels = exp.label(lm, "recipient")
    cache = exp._role_dir("recipient")

    idx = np.flatnonzero((exp.facts["split"] == "test").to_numpy() & labels["loc_ok"].to_numpy())
    rows = exp.facts.iloc[idx]
    aliases = list(rows["aliases"])
    gen = dict(max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, verbose=False)
    out = pd.DataFrame(
        {
            "fact_id": rows["fact_id"].to_numpy(),
            "relation": rows["relation"].to_numpy(),
            "subject": rows["subject"].to_numpy(),
            "popularity": rows["popularity"].to_numpy(),
            "base_correct": labels["correct"].to_numpy()[idx],
            "base_generation": labels["generation"].to_numpy()[idx],
        }
    )

    def stage(key: str, make) -> pd.DataFrame:
        path = cache / f"probe_{key}.parquet"
        if path.exists():
            done = pd.read_parquet(path)
            if done["fact_id"].tolist() == out["fact_id"].tolist():
                exp.log(f"[sondas {name}] {key}: en caché")
                return done
        t0 = time.time()
        done = make()
        done.insert(0, "fact_id", out["fact_id"].to_numpy())
        done.to_parquet(path, index=False)
        exp.timings[f"probe_{key}"] = time.time() - t0
        exp.log(f"[sondas {name}] {key}: listo en {(time.time() - t0) / 60:.1f} min")
        return done

    def generate(prompts) -> pd.DataFrame:
        g = run_base(lm, prompts, **gen)
        return pd.DataFrame({"generation": g.text, "correct": [is_correct(t, a) for t, a in zip(g.text, aliases)]})

    def fewshot() -> pd.DataFrame:
        pool = exp.facts[exp.facts["split"] == "fit"]
        prompts = build_fewshot_prompts(rows, pool, exp.relations, k=FEWSHOT_K, seed=cfg.seed)
        df = generate(prompts)
        df["n_shots"] = [p.text.count(exp.relations.fewshot_sep) for p in prompts]
        return df

    def ranking() -> pd.DataFrame:
        cands = ranking_candidates(exp.facts, rows, seed=cfg.seed)
        prompts = [exp.prompts[i] for i in idx]
        # Same batch as the generations. A larger one is not safe: the full logits are
        # batch x tokens x vocabulary, and Gemma's vocabulary has 256k entries (a batch
        # of 256 ran a 32 GB GPU out of memory).
        rank, lp_true, best = rank_of_answer(lm, prompts, cands, cfg.batch_size, verbose)
        return pd.DataFrame({"rank": rank, "n_candidates": [len(c) for c in cands], "answer_logprob": lp_true, "best_candidate": best})

    parts = {
        "rerun": stage("rerun", lambda: generate([exp.prompts[i] for i in idx])),
        "paraphrase": stage("paraphrase", lambda: generate(build_prompts(rows, exp.relations, "paraphrase"))),
        "fewshot": stage("fewshot", fewshot),
        "rank": stage("rank", ranking),
    }
    unload(lm)
    del lm

    for key in ("rerun", "paraphrase", "fewshot"):
        out[f"{key}_generation"] = parts[key]["generation"].to_numpy()
        out[f"{key}_correct"] = parts[key]["correct"].to_numpy()
    out["n_shots"] = parts["fewshot"]["n_shots"].to_numpy()
    for col in ("rank", "n_candidates", "answer_logprob", "best_candidate"):
        out[col] = parts["rank"][col].to_numpy()
    out["rank_first"] = (out["rank"] == 1) & (out["n_candidates"] > 1)
    out["dark_memory"] = ~out["base_correct"] & (out["fewshot_correct"] | out["paraphrase_correct"] | out["rank_first"])
    out.to_parquet(exp.out_dir / "probes.parquet", index=False, compression="zstd")

    exp.timings["wall_total"] = time.time() - t_start
    exp.save_config()
    text = probe_summary(out, model_id)
    (exp.out_dir / "summary.txt").write_text(text + "\n")
    if verbose:
        print("\n" + text, flush=True)
    return out


def probe_summary(df: pd.DataFrame, model_id: str) -> str:
    """Compact text block for one model's probes."""
    miss, hit = ~df["base_correct"], df["base_correct"]
    n_miss, n_hit = int(miss.sum()), int(hit.sum())

    def rate(mask, of) -> str:
        n = int(of.sum())
        return f"{100 * (mask & of).sum() / n:.1f}% ({int((mask & of).sum())}/{n})" if n else "n/d"

    same = (df["rerun_generation"] == df["base_generation"]).mean()
    L = [
        f"=== Sondas {model_id} ===",
        f"preguntas de test: {len(df)} | aciertos de base: {n_hit} ({100 * n_hit / len(df):.1f}%) | fallos: {n_miss}",
        "-- Corrida repetida sin parche (otros lotes) --",
        f"  generaciones idénticas a las etiquetas: {100 * same:.1f}%",
        f"  fallo -> acierto por ruido numérico: {rate(df['rerun_correct'], miss)}",
        f"  acierto -> fallo por ruido numérico: {rate(~df['rerun_correct'], hit)}",
        "-- Competidores sin donante (una pasada extra del receptor) --",
    ]
    for key, label in (("paraphrase", "paráfrasis"), ("fewshot", "3-shot")):
        c = df[f"{key}_correct"]
        L.append(
            f"  {label:<11} exactitud {100 * c.mean():.1f}% | rescata {rate(c, miss)} de los fallos | "
            f"daña {rate(~c, hit)} de los aciertos"
        )
    L += [
        "-- Memorias oscuras entre los fallos (pasan al menos una prueba) --",
        f"  3-shot: {rate(df['fewshot_correct'], miss)} | paráfrasis: {rate(df['paraphrase_correct'], miss)} | "
        f"primer lugar entre <= {MAX_CANDIDATES} candidatas: {rate(df['rank_first'], miss)}",
        f"  memorias oscuras: {rate(df['dark_memory'], miss)}",
    ]
    return "\n".join(L)


def probes_path(results_root: str | Path, hito: str, model_id: str) -> Path:
    return Path(results_root) / hito / "probes" / model_id.split("/")[-1] / "probes.parquet"
