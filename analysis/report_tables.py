"""Tables and figures of REPORT.md, from the files in results/ (no GPU needed).

    PYTHONPATH=src python analysis/report_tables.py

Writes results/report/*.csv and results/report/fig_*.png and prints the tables
as Markdown.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from latkeys import plots
from latkeys.data import REPO_ROOT, build_fewshot_prompts, build_prompts, load_facts, load_relations
from latkeys.metrics import bootstrap_ci
from latkeys.scoring import answers_overlap

RES = REPO_ROOT / "results"
OUT = RES / "report"
BASE_PAIRS = ["P1", "P3", "P4", "P2", "Ref"]  # Hito 3, by donor size
NEW_PAIRS = ["P5", "P6"]  # Hito 6: 14B recipient
PAIRS = BASE_PAIRS + NEW_PAIRS
LABEL = {
    "P1": "P1 · Qwen 1.5B → Qwen 7B", "P3": "P3 · Qwen 1.5B → Llama 8B", "P4": "P4 · Granite 2B → Gemma 9B",
    "P2": "P2 · Llama 3B → Llama 8B", "Ref": "Ref · Mistral 7B → Llama 8B",
    "P5": "P5 · Qwen 7B → Qwen 14B", "P6": "P6 · Llama 8B → Qwen 14B",
}
RECIPIENT = {"P1": "Qwen2.5-7B", "P3": "Llama-3.1-8B", "P2": "Llama-3.1-8B", "Ref": "Llama-3.1-8B", "P4": "gemma-2-9b",
             "P5": "Qwen2.5-14B", "P6": "Qwen2.5-14B"}
# where each pair's rescue run and its recipient's probes live
PAIR_DIR = {**{p: "h3" for p in BASE_PAIRS}, **{p: "h6" for p in NEW_PAIRS}}
PROBE_DIR = {**{p: "h5" for p in BASE_PAIRS}, **{p: "h6" for p in NEW_PAIRS}}
CONTROLS = ("random_rotation", "shuffled_rotation", "noise")


def pct(x: float, digits: int = 1) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{100 * x:.{digits}f}%"


def ci(d: dict, signed: bool = False) -> str:
    f = "+.1f" if signed else ".1f"
    return f"{100 * d['estimate']:{f}} [{100 * d['ci_low']:{f}}, {100 * d['ci_high']:{f}}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def load_pair(pair: str):
    d = RES / PAIR_DIR[pair] / pair
    metrics = json.loads((d / "metrics.json").read_text())
    config = json.loads((d / "config.json").read_text())
    pq = pd.read_parquet(d / "per_question.parquet")
    probes = pd.read_parquet(RES / PROBE_DIR[pair] / "probes" / RECIPIENT[pair] / "probes.parquet").set_index("fact_id")
    return metrics, config, pq, probes


def joined(pq: pd.DataFrame, probes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """One row per test question (donor-key run) plus the mean outcome of each control."""
    dk = pq[pq["condition"] == "donor_key"].set_index("fact_id")
    j = dk.join(probes[["dark_memory", "fewshot_correct", "paraphrase_correct", "rank_first", "rerun_correct", "base_correct"]], rsuffix="_h5")
    assert (j["base_correct"] == j["base_correct_h5"]).all(), "las etiquetas de H3 y H5 no coinciden"
    ctrl = {c: pq[pq["condition"] == c].groupby("fact_id")["patched_correct"].mean().reindex(j.index).to_numpy() for c in CONTROLS}
    return j, ctrl


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    facts = load_facts().set_index("fact_id")
    t_transfer, t_rescue, t_knows, t_default, t_dark, t_comp, t_cost, t_pop, t_share = [], [], [], [], [], [], [], [], []
    fig_adv, fig_adv_knows, fig_comp, fig_transfer = [], [], [], []

    for pair in PAIRS:
        m, cfg, pq, probes = load_pair(pair)
        tr, rs = m["transfer"], m["rescue"]
        j, ctrl = joined(pq, probes)
        miss = ~j["base_correct"].to_numpy()
        knows = j["donor_correct"].to_numpy()
        dark = miss & j["dark_memory"].to_numpy()
        got = j["patched_correct"].to_numpy().astype(float)
        subj = j["subject"].to_numpy()

        def diff(mask, control="noise") -> dict:
            return bootstrap_ci((got - ctrl[control]) * mask, subj, weights=mask)

        def rate(values, mask) -> float:
            return float(np.asarray(values, dtype=float)[mask].mean()) if mask.sum() else float("nan")

        # ---- transfer
        t_transfer.append({
            "Pareja": LABEL[pair], "Capas (ℓ_A, ℓ_B)": str(tuple(m["best_layers"])), "Swaps": tr["n_swaps"],
            "Llave rotada": ci(tr["rotation"]), "Self-swap": pct(tr["self_swap"]["estimate"]),
            "Rot. aleatoria": pct(tr["random_rotation"]["estimate"]), "Rot. barajada": pct(tr["shuffled_rotation"]["estimate"]),
            "Retención": f"{100 * tr['retention_vs_self_swap']:.0f}%",
        })
        fig_transfer.append({"pair": pair, "label": LABEL[pair], "rotation": tr["rotation"], "self_swap": tr["self_swap"]["estimate"],
                             "control": max(tr["random_rotation"]["estimate"], tr["shuffled_rotation"]["estimate"])})

        # ---- rescue, all failures
        o = {k: rs[k]["oracle"] for k in ("donor_key", *CONTROLS)}
        t_rescue.append({
            "Pareja": LABEL[pair], "Fallos": o["donor_key"]["n_base_miss"],
            "Llave del donante": f"{pct(o['donor_key']['rescue_rate'])} ({o['donor_key']['rescued']})",
            "Rot. aleatoria": pct(o["random_rotation"]["rescue_rate"]), "Rot. barajada": pct(o["shuffled_rotation"]["rescue_rate"]),
            "Ruido": pct(o["noise"]["rescue_rate"]), "Sin parche": pct(rate(j["rerun_correct"], miss), 2),
            "Donante − ruido (puntos)": ci(rs["donor_minus_control"]["noise"]["all"], signed=True),
            "Daño si interviene siempre": pct(rs["donor_key"]["always"]["damage_rate"]),
        })
        fig_adv.append({"pair": pair, "label": LABEL[pair], **rs["donor_minus_control"]["noise"]["all"]})
        fig_adv_knows.append({"pair": pair, "label": LABEL[pair], **rs["donor_minus_control"]["noise"]["donor_knows"]})
        t_share.append({
            "Pareja": LABEL[pair], "Exactitud del donante": pct(float(j["donor_correct"].mean())),
            "Exactitud del receptor": pct(float(j["base_correct"].mean())), "Fallos del receptor": int(miss.sum()),
            "…que el donante sabe": f"{int((miss & knows).sum())} ({pct((miss & knows).sum() / miss.sum())})",
            "Rescate ahí, llave del donante": pct(rate(got, miss & knows)), "Rescate ahí, ruido": pct(rate(ctrl["noise"], miss & knows)),
            "Donante − ruido, todos los fallos (puntos)": ci(rs["donor_minus_control"]["noise"]["all"], signed=True),
        })

        # ---- by donor knowledge
        for label, mask in (("sabe", miss & knows), ("no sabe", miss & ~knows)):
            t_knows.append({
                "Pareja": LABEL[pair], "El donante": label, "Fallos": int(mask.sum()), "Llave del donante": pct(rate(got, mask)),
                "Rot. aleatoria": pct(rate(ctrl["random_rotation"], mask)), "Rot. barajada": pct(rate(ctrl["shuffled_rotation"], mask)),
                "Ruido": pct(rate(ctrl["noise"], mask)), "Donante − ruido (puntos)": ci(diff(mask), signed=True),
            })

        # ---- default answers removed (post hoc)
        av = pd.read_csv(RES / PAIR_DIR[pair] / pair / "avoided_answers.csv")
        forms = {}
        for rel, answers in av.groupby("relation")["answer"]:
            rows = facts[(facts["relation"] == rel) & facts["answer"].isin(list(answers))]
            forms[rel] = sorted({f for al in rows["aliases"] for f in al} | set(answers))
        default = np.array([answers_overlap(list(facts.at[f, "aliases"]), forms.get(facts.at[f, "relation"], [])) for f in j.index])
        mask = miss & knows & ~default
        t_default.append({
            "Pareja": LABEL[pair], "Fallos": int(mask.sum()), "Llave del donante": pct(rate(got, mask)),
            "Rot. aleatoria": pct(rate(ctrl["random_rotation"], mask)), "Rot. barajada": pct(rate(ctrl["shuffled_rotation"], mask)),
            "Ruido": pct(rate(ctrl["noise"], mask)), "Donante − ruido (puntos)": ci(diff(mask), signed=True),
        })

        # ---- dark memories
        for label, mask in (("memorias oscuras", dark), ("oscuras y el donante sabe", dark & knows),
                            ("oscuras y el donante no sabe", dark & ~knows), ("fallos no oscuros", miss & ~dark)):
            t_dark.append({
                "Pareja": LABEL[pair], "Subconjunto": label, "Fallos": int(mask.sum()), "Llave del donante": pct(rate(got, mask)),
                "Rot. aleatoria": pct(rate(ctrl["random_rotation"], mask)), "Rot. barajada": pct(rate(ctrl["shuffled_rotation"], mask)),
                "Ruido": pct(rate(ctrl["noise"], mask)), "Donante − ruido (puntos)": ci(diff(mask), signed=True),
            })

        # ---- competitors (used only on base failures, like the oracle)
        para, shot = j["paraphrase_correct"].to_numpy(), j["fewshot_correct"].to_numpy()
        rescued = miss & (got > 0)
        t_comp.append({
            "Pareja": LABEL[pair], "Fallos": int(miss.sum()), "Llave del donante": pct(rate(got, miss)),
            "Paráfrasis": pct(rate(para, miss)), "3-shot": pct(rate(shot, miss)),
            "Rescates de la llave": int(rescued.sum()),
            "…que también logra paráfrasis o 3-shot": int((rescued & (para | shot)).sum()),
            "…que son memorias oscuras": int((rescued & dark).sum()),
        })
        fig_comp.append({"pair": pair, "label": LABEL[pair], "donor_key": rate(got, miss), "noise": rate(ctrl["noise"], miss),
                         "paraphrase": rate(para, miss), "fewshot": rate(shot, miss)})
        t_cost.append({
            "Pareja": LABEL[pair], "Fracción intervenida": pct(miss.mean()),
            "Costo extra, llave del donante": pct(rs["donor_key"]["oracle"]["extra_cost"]),
            "Δ exactitud (puntos)": f"{rs['donor_key']['oracle']['delta_acc_pp']:+.1f}",
            "Δ exactitud, paráfrasis": f"{100 * (miss & para).mean():+.1f}", "Δ exactitud, 3-shot": f"{100 * (miss & shot).mean():+.1f}",
        })

        # ---- popularity quintiles
        q = pd.qcut(j["popularity"].rank(method="first"), 5, labels=False).to_numpy()
        for k in range(5):
            mask = miss & (q == k)
            t_pop.append({"Pareja": LABEL[pair], "Quintil de popularidad": k + 1, "Fallos": int(mask.sum()),
                          "Llave del donante": pct(rate(got, mask)), "Ruido": pct(rate(ctrl["noise"], mask)),
                          "3-shot": pct(rate(shot, mask))})

    # ---- recipients: dark memories and noise floor
    t_recip = []
    for hito, name, label in (("h5", "Qwen2.5-7B", "Qwen2.5-7B"), ("h5", "Llama-3.1-8B", "Llama-3.1-8B"),
                              ("h5", "gemma-2-9b", "Gemma-2-9B"), ("h6", "Qwen2.5-14B", "Qwen2.5-14B")):
        p = pd.read_parquet(RES / hito / "probes" / name / "probes.parquet")
        miss, hit = ~p["base_correct"], p["base_correct"]
        t_recip.append({
            "Receptor": label, "Exactitud": pct(hit.mean()), "Fallos": int(miss.sum()),
            "3-shot": pct((p["fewshot_correct"] & miss).sum() / miss.sum()), "Paráfrasis": pct((p["paraphrase_correct"] & miss).sum() / miss.sum()),
            "1.º entre ≤ 50": pct((p["rank_first"] & miss).sum() / miss.sum()),
            "Memorias oscuras": f"{pct((p['dark_memory']).sum() / miss.sum())} ({int(p['dark_memory'].sum())})",
            "Sin parche: fallo→acierto": f"{pct((p['rerun_correct'] & miss).sum() / miss.sum(), 2)} ({int((p['rerun_correct'] & miss).sum())})",
            "Daño si se usa siempre: paráfrasis / 3-shot": f"{pct((~p['paraphrase_correct'] & hit).sum() / hit.sum())} / {pct((~p['fewshot_correct'] & hit).sum() / hit.sum())}",
        })

    # ---- prompt length of the competitors, in tokens (cost of one extra pass)
    from latkeys.keys import token_lengths
    from latkeys.models import load_tokenizer

    rel = load_relations()
    allf = load_facts()
    test, fit = allf[allf["split"] == "test"], allf[allf["split"] == "fit"]
    tok = load_tokenizer("Qwen/Qwen2.5-0.5B")
    lens = {
        "plantilla": token_lengths(tok, build_prompts(test, rel)).mean(),
        "paráfrasis": token_lengths(tok, build_prompts(test, rel, "paraphrase")).mean(),
        "3-shot": token_lengths(tok, build_fewshot_prompts(test, fit, rel, k=3, seed=0)).mean(),
    }
    t_len = pd.DataFrame([{"Prompt": k, "Tokens (media, tokenizer de Qwen2.5)": f"{v:.1f}", "Respecto a la plantilla": f"{v / lens['plantilla']:.1f}×"} for k, v in lens.items()])

    tables = {
        "transfer": pd.DataFrame(t_transfer), "rescue": pd.DataFrame(t_rescue), "by_donor_knowledge": pd.DataFrame(t_knows),
        "donor_knows_non_default": pd.DataFrame(t_default), "dark_memories_rescue": pd.DataFrame(t_dark),
        "recipients": pd.DataFrame(t_recip), "competitors": pd.DataFrame(t_comp), "cost": pd.DataFrame(t_cost),
        "popularity": pd.DataFrame(t_pop), "prompt_lengths": t_len, "donor_coverage": pd.DataFrame(t_share),
    }
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n### {name}\n\n{md(df)}")

    # ---- figures, in Spanish (results/report) and in English (results/report/en).
    # The plain names hold the five pairs of Hito 3; "_with_14b" adds the two pairs of Hito 6.
    for lang, out in (("es", OUT), ("en", OUT / "en")):
        out.mkdir(parents=True, exist_ok=True)
        t = FIG_TEXT[lang]
        for suffix, keep in (("", BASE_PAIRS), ("_with_14b", PAIRS)):
            pick = lambda rows: [r for r in rows if r["pair"] in keep]
            plots.plot_advantage_by_pair(pick(fig_adv), out / f"fig_advantage_over_noise{suffix}.png", t["adv_title"], t["adv_sub_all"], t["adv_x"])
            plots.plot_advantage_by_pair(pick(fig_adv_knows), out / f"fig_advantage_over_noise_donor_knows{suffix}.png", t["adv_title"], t["adv_sub_knows"], t["adv_x"])
            plots.plot_dots_by_pair(
                pick(fig_comp), [("donor_key", t["donor_key"], "o", plots.BLUE), ("noise", t["noise"], "o", plots.GRAY),
                                 ("paraphrase", t["paraphrase"], "s", plots.TEXT), ("fewshot", "3-shot", "^", plots.TEXT)],
                out / f"fig_rescue_vs_competitors{suffix}.png", t["comp_title"], t["comp_sub"], t["comp_x"])
            plots.plot_dots_by_pair(
                [{"label": r["label"], "rotation": r["rotation"]["estimate"], "self_swap": r["self_swap"], "control": r["control"]} for r in pick(fig_transfer)],
                [("rotation", t["rotation"], "o", plots.BLUE), ("self_swap", t["self_swap"], "s", plots.TEXT), ("control", t["control"], "o", plots.GRAY)],
                out / f"fig_transfer_by_pair{suffix}.png", t["tr_title"], t["tr_sub"], t["tr_x"])
    print(f"\nfiguras y tablas en {OUT}")


FIG_TEXT = {
    "es": {
        "adv_title": "Rescate: llave del donante menos el control de ruido",
        "adv_sub_all": "Detector oráculo, todos los fallos del receptor · parejas por tamaño del donante",
        "adv_sub_knows": "Detector oráculo, fallos donde el donante sabe el hecho · parejas por tamaño del donante",
        "adv_x": "Diferencia en la tasa de rescate, en puntos porcentuales\n(línea = IC 95%; azul = el intervalo excluye el 0)",
        "donor_key": "Llave del donante", "noise": "Control de ruido", "paraphrase": "Paráfrasis",
        "comp_title": "Fallos del receptor que recupera cada método",
        "comp_sub": "Cada método se aplica solo a las preguntas que el receptor falla (detector oráculo)",
        "comp_x": "Tasa de rescate: fallo → acierto, % de los fallos del receptor",
        "rotation": "Llave rotada del donante", "self_swap": "Llave propia del receptor (self-swap)", "control": "Peor control de rotación",
        "tr_title": "Transferencia: la llave de otro sujeto cambia la respuesta",
        "tr_sub": "Exactitud de transferencia en test · el receptor contesta la respuesta del sujeto cuya llave recibió",
        "tr_x": "% de swaps en que el receptor contesta la respuesta del otro sujeto",
    },
    "en": {
        "adv_title": "Rescue: donor key minus the noise control",
        "adv_sub_all": "Oracle gate, all recipient failures · pairs ordered by donor size",
        "adv_sub_knows": "Oracle gate, failures where the donor knows the fact · pairs ordered by donor size",
        "adv_x": "Difference in rescue rate, percentage points\n(line = 95% CI; blue = the interval excludes 0)",
        "donor_key": "Donor key", "noise": "Noise control", "paraphrase": "Paraphrase",
        "comp_title": "Recipient failures recovered by each method",
        "comp_sub": "Each method is applied only to the questions the recipient fails (oracle gate)",
        "comp_x": "Rescue rate: failure → correct, % of the recipient's failures",
        "rotation": "Rotated donor key", "self_swap": "Recipient's own key (self-swap)", "control": "Worst rotation control",
        "tr_title": "Transfer: another subject's key changes the answer",
        "tr_sub": "Transfer accuracy on test · the recipient gives the answer of the subject whose key it received",
        "tr_x": "% of swaps where the recipient gives the other subject's answer",
    },
}


if __name__ == "__main__":
    main()
