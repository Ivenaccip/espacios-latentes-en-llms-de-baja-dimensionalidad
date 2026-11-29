"""Facts, templates, prompts and splits (HANDOFF §4.2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .scoring import answers_overlap, normalize

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTS_PATH = REPO_ROOT / "data" / "facts.parquet"
RELATIONS_PATH = REPO_ROOT / "configs" / "relations.yaml"
PAIRS_PATH = REPO_ROOT / "configs" / "pairs.yaml"

SUBJECT_SLOT = "{subject}"
SPLIT_SEED = 0
# Fractions of *subjects*. The split does not depend on the pair or on what any
# model knows, so it is identical for every pair.
SPLIT_FRACTIONS = {"fit": 0.50, "val": 0.10, "test": 0.40}


# --------------------------------------------------------------------- prompts


@dataclass(frozen=True)
class Prompt:
    """A prompt and the character span [subj_start, subj_end) of its subject."""

    text: str
    subj_start: int
    subj_end: int

    @property
    def subject(self) -> str:
        return self.text[self.subj_start:self.subj_end]


def render(template: str, subject: str, prefix: str = "") -> Prompt:
    """Fill a template. `prefix` is prepended verbatim (few-shot examples)."""
    if template.count(SUBJECT_SLOT) != 1:
        raise ValueError(f"la plantilla debe tener {SUBJECT_SLOT} exactamente una vez: {template!r}")
    before, _, after = template.partition(SUBJECT_SLOT)
    start = len(prefix) + len(before)
    return Prompt(prefix + before + subject + after, start, start + len(subject))


@dataclass(frozen=True)
class Relations:
    templates: dict[str, str]
    paraphrases: dict[str, str]
    fewshot_sep: str

    def names(self) -> list[str]:
        return list(self.templates)


def load_relations(path: Path = RELATIONS_PATH) -> Relations:
    cfg = yaml.safe_load(Path(path).read_text())
    rels = cfg["relations"]
    return Relations(
        templates={k: v["template"] for k, v in rels.items()},
        paraphrases={k: v["paraphrase"] for k, v in rels.items()},
        fewshot_sep=cfg.get("fewshot_sep", "\n"),
    )


def load_pairs(path: Path = PAIRS_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def build_prompts(facts: pd.DataFrame, relations: Relations, kind: str = "template") -> list[Prompt]:
    """One prompt per fact. `kind` is "template" or "paraphrase"."""
    table = relations.templates if kind == "template" else relations.paraphrases
    return [render(table[r], s) for r, s in zip(facts["relation"], facts["subject"])]


def build_fewshot_prompts(
    facts: pd.DataFrame,
    pool: pd.DataFrame,
    relations: Relations,
    k: int = 3,
    seed: int = 0,
) -> list[Prompt]:
    """k-shot prompts: k solved examples of the same relation, then the question.

    Examples come from `pool` (pass the `fit` split) and never share the subject
    or the answer of the question, so they cannot give the answer away. If a
    relation has too few such examples the prompt gets fewer than k shots. The
    choice is deterministic per fact.
    """
    by_rel = {r: g.reset_index(drop=True) for r, g in pool.groupby("relation")}
    out = []
    for fact_id, rel, subj, aliases in zip(facts["fact_id"], facts["relation"], facts["subject"], facts["aliases"]):
        cand = by_rel[rel]
        rng = np.random.default_rng(_stable_int(f"fewshot:{seed}:{fact_id}"))
        shots = []
        for j in rng.permutation(len(cand)):
            ex = cand.iloc[int(j)]
            if ex["subject"] == subj or answers_overlap(list(ex["aliases"]), list(aliases)):
                continue
            shots.append(render(relations.templates[rel], ex["subject"]).text + " " + ex["answer"] + ".")
            if len(shots) == k:
                break
        prefix = "".join(s + relations.fewshot_sep for s in shots)
        out.append(render(relations.templates[rel], subj, prefix=prefix))
    return out


# ----------------------------------------------------------------------- facts


def load_facts(path: Path = FACTS_PATH, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Load facts and add the `split` and `pop_quintile` columns."""
    facts = pd.read_parquet(path)
    facts["aliases"] = facts["aliases"].map(list)
    facts["split"] = [assign_split(s, seed) for s in facts["subject"]]
    facts["pop_quintile"] = pd.qcut(facts["popularity"].rank(method="first"), 5, labels=False) + 1
    return facts


def _stable_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def assign_split(subject: str, seed: int = SPLIT_SEED) -> str:
    """Deterministic split of a subject: same subject -> same split, always.

    Uses a hash of the normalized subject, so the assignment does not depend on
    row order, on the pair, or on which other facts exist.
    """
    u = (_stable_int(f"split:{seed}:{normalize(subject)}") % 10_000) / 10_000
    acc = 0.0
    for name, frac in SPLIT_FRACTIONS.items():
        acc += frac
        if u < acc:
            return name
    return "test"


def subsample_facts(facts: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Deterministic subsample that keeps whole subjects together (smoke runs)."""
    if n >= len(facts):
        return facts
    order = sorted(facts["subject"].unique(), key=lambda s: _stable_int(f"sub:{seed}:{s}"))
    keep, total = set(), 0
    counts = facts["subject"].value_counts()
    for s in order:
        if total >= n:
            break
        keep.add(s)
        total += int(counts[s])
    return facts[facts["subject"].isin(keep)].reset_index(drop=True)


# ------------------------------------------------------------ transfer partners


def choose_swap_partners(
    facts: pd.DataFrame,
    seed: int = 0,
    avoid: dict[str, list[str]] | None = None,
    k: int = 1,
) -> pd.DataFrame:
    """For each fact X pick up to `k` facts Y of the same relation to take the key from.

    Y must have a different subject and an answer that cannot be confused with
    X's. `avoid` maps a relation to answers Y must not have, with their aliases
    (see `frequent_answers` and `generated_answer_shares`): a broken key makes a
    model fall back to a default answer for the relation, and if that would be
    graded as Y's answer the controls "succeed" by base rate.

    Returns columns [fact_id, partner_id]; facts without a valid partner are
    omitted. Deterministic given the set of facts and the seed.
    """
    rows = []
    for rel, g in facts.groupby("relation", sort=True):
        g = g.sort_values("fact_id").reset_index(drop=True)
        answers = [list(a) for a in g["aliases"]]
        barred = (avoid or {}).get(rel) or []
        ok = [not (barred and answers_overlap(a, barred)) for a in answers]
        rng = np.random.default_rng(_stable_int(f"partners:{seed}:{rel}"))
        for i in range(len(g)):
            found = 0
            for j in rng.permutation(len(g))[:64]:
                j = int(j)
                if j == i or not ok[j] or g.at[j, "subject"] == g.at[i, "subject"]:
                    continue
                if answers_overlap(answers[i], answers[j]):
                    continue
                rows.append((g.at[i, "fact_id"], g.at[j, "fact_id"]))
                found += 1
                if found == k:
                    break
    return pd.DataFrame(rows, columns=["fact_id", "partner_id"])


def frequent_answers(facts: pd.DataFrame) -> dict[str, str]:
    """Per relation, the answer shared by the most facts (ties: alphabetical)."""
    out = {}
    for rel, g in facts.groupby("relation", sort=True):
        counts = g["answer"].map(normalize).value_counts()
        top = sorted(counts[counts == counts.max()].index)[0]
        out[rel] = g.loc[g["answer"].map(normalize) == top, "answer"].iloc[0]
    return out


def generated_answer_shares(
    facts: pd.DataFrame, generations, vocabulary: pd.DataFrame | None = None
) -> dict[str, list[tuple[str, float]]]:
    """Per relation, how often a model generates each answer, whatever the subject.

    `generations[i]` is the model's output for `facts` row i. A generation counts
    for an answer when it starts with that answer or one of its aliases; the
    candidate answers are those of `vocabulary` (default: `facts`). Returns, per
    relation, [(answer, share of the relation's questions)], most frequent first.
    """
    vocabulary = facts if vocabulary is None else vocabulary
    out = {}
    gens = pd.Series(list(generations), index=facts.index)
    for rel, g in facts.groupby("relation", sort=True):
        v = vocabulary[vocabulary["relation"] == rel]
        freq = v["answer"].map(normalize).value_counts()
        surface: dict[str, str] = {}  # normalized surface form -> normalized canonical answer
        canonical: dict[str, str] = {}
        for answer, aliases in zip(v["answer"], v["aliases"]):
            c = normalize(answer)
            canonical.setdefault(c, answer)
            for form in [answer, *aliases]:
                f = normalize(form)
                if f and (f not in surface or freq[c] > freq[surface[f]]):
                    surface[f] = c
        counts: dict[str, int] = {}
        for gen in gens[g.index]:
            words = normalize(gen).split()
            for n in range(len(words), 0, -1):
                c = surface.get(" ".join(words[:n]))
                if c is not None:
                    counts[c] = counts.get(c, 0) + 1
                    break
        out[rel] = [(canonical[c], counts[c] / len(g)) for c in sorted(counts, key=lambda c: (-counts[c], c))]
    return out


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")
