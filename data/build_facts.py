"""Build `data/facts.parquet` from PopQA (HANDOFF §4.2).

Reproducible: the raw file is pinned to a dataset revision and checked by
sha256, and the output does not depend on row order or on any random seed.

    python data/build_facts.py            # downloads the raw TSV if missing
    python data/build_facts.py --check    # rebuild and compare with the committed parquet

Schema of the output: fact_id, subject, relation, answer, aliases (list), popularity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from latkeys.scoring import clean_aliases, normalize, starts_with_answer  # noqa: E402

POPQA_REPO = "akariasai/PopQA"
POPQA_REVISION = "098765c79ea10a2cb19c828324e33281b8336ec0"
POPQA_FILE = "test.tsv"
POPQA_SHA256 = "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"

RAW_PATH = ROOT / "data" / "raw" / "popqa_test.tsv"
OUT_PATH = ROOT / "data" / "facts.parquet"
STATS_PATH = ROOT / "data" / "facts_stats.json"

COLUMNS = ["fact_id", "subject", "relation", "answer", "aliases", "popularity"]
MAX_SUBJECT_CHARS = 120


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(path: Path = RAW_PATH) -> Path:
    if not path.exists():
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            POPQA_REPO, POPQA_FILE, repo_type="dataset", revision=POPQA_REVISION
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(cached).read_bytes())
    digest = sha256_of(path)
    if digest != POPQA_SHA256:
        raise RuntimeError(f"sha256 inesperado para {path}: {digest}")
    return path


def answer_in_subject(subject: str, answers: list[str]) -> bool:
    """True if an accepted answer appears in the subject as whole words.

    Example: "Babino, Haiti" -> country "Haiti". Those facts can be answered by
    copying from the prompt, so they say nothing about memory.
    """
    words = normalize(subject).split()
    for a in answers:
        target = normalize(a)
        if not target:
            continue
        for i in range(len(words)):
            if starts_with_answer(" ".join(words[i:]), target):
                return True
    return False


def build(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(raw_path, sep="\t", keep_default_na=False)
    stats: dict = {"source": f"{POPQA_REPO}@{POPQA_REVISION}", "raw_rows": int(len(raw))}

    raw["subj"] = raw["subj"].str.replace(r"\s+", " ", regex=True).str.strip()
    raw = raw.sort_values("id", kind="stable").reset_index(drop=True)

    empty = raw["subj"] == ""
    too_long = raw["subj"].str.len() > MAX_SUBJECT_CHARS
    stats["dropped_empty_subject"] = int(empty.sum())
    stats["dropped_long_subject"] = int((too_long & ~empty).sum())
    raw = raw[~(empty | too_long)]

    # Same name + relation pointing to different Wikidata entities: the prompt
    # cannot tell them apart, so every such row goes.
    n_entities = raw.groupby(["subj", "prop"])["s_uri"].transform("nunique")
    stats["dropped_ambiguous_subject_rows"] = int((n_entities > 1).sum())
    raw = raw[n_entities == 1]

    # One fact per (entity, relation). PopQA repeats the row for multi-valued
    # relations and `possible_answers` already holds the union of all values.
    before = len(raw)
    raw = raw.drop_duplicates(["s_uri", "prop"], keep="first")
    stats["merged_multi_valued_rows"] = int(before - len(raw))

    rows = []
    dropped_leak = dropped_no_answer = 0
    for r in raw.itertuples(index=False):
        aliases = clean_aliases(r.obj, json.loads(r.possible_answers))
        if not aliases:
            dropped_no_answer += 1
            continue
        if answer_in_subject(r.subj, aliases):
            dropped_leak += 1
            continue
        rows.append(
            {
                "fact_id": f"popqa-{int(r.id)}",
                "subject": r.subj,
                "relation": r.prop,
                "answer": aliases[0],
                "aliases": aliases,
                "popularity": int(r.s_pop),
            }
        )
    stats["dropped_answer_in_subject"] = dropped_leak
    stats["dropped_no_valid_answer"] = dropped_no_answer

    facts = pd.DataFrame(rows, columns=COLUMNS)
    facts = facts.sort_values(["relation", "fact_id"], kind="stable").reset_index(drop=True)
    assert facts["fact_id"].is_unique

    stats["facts"] = int(len(facts))
    stats["subjects"] = int(facts["subject"].nunique())
    stats["relations"] = int(facts["relation"].nunique())
    stats["facts_per_relation"] = {k: int(v) for k, v in facts["relation"].value_counts().sort_index().items()}
    q = facts["popularity"].quantile([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    stats["popularity_quantiles"] = {f"{k:.1f}": int(v) for k, v in q.items()}
    return facts, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_PATH)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--check", action="store_true", help="rebuild and compare with the existing parquet")
    args = ap.parse_args()

    facts, stats = build(download_raw(args.raw))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.check:
        old = pd.read_parquet(args.out)
        old["aliases"] = old["aliases"].map(list)
        same = old.to_dict("records") == facts.to_dict("records")
        print("facts.parquet coincide con la reconstrucción:", same)
        sys.exit(0 if same else 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(args.out, index=False)
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(f"Escrito {args.out} ({len(facts)} hechos)")


if __name__ == "__main__":
    main()
