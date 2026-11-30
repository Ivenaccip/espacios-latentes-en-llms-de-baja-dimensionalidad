"""LaTeX tables of report/report.tex, from the CSV files written by report_tables.py.

    PYTHONPATH=src python analysis/report_tables.py && python analysis/latex_tables.py

Writes report/tables/*.tex and copies the English figures to report/figures/.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "report"
OUT = ROOT / "report" / "tables"
FIGS = ROOT / "report" / "figures"


def tex(value) -> str:
    """Escape one cell. Signed numbers and intervals go in math mode."""
    s = str(value)
    s = s.replace(" · ", ": ").replace("→", r"$\to$").replace("−", "-")
    if re.fullmatch(r"[+-]?\d[\d.]* \[[+-]?[\d.]+, [+-]?[\d.]+\]", s):
        return "$" + s.replace("[", r"\,[") + "$"
    if re.fullmatch(r"[+-]\d[\d.]*", s):
        return f"${s}$"
    if re.fullmatch(r"\d{4,}", s):
        s = f"{int(s):,}"
    s = re.sub(r"(?<=\()(\d{4,})(?=\))", lambda m: f"{int(m.group(1)):,}", s)
    return s.replace("%", r"\%").replace("_", r"\_")


def pair(label: str) -> str:
    return tex(label)


def write(name: str, header: list[str], rows: list[list], align: str, group: str | None = None) -> None:
    """`group` is an optional first header line (e.g. \\multicolumn spans)."""
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    if group:
        lines.append(group)
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        cells = [tex(c) for c in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(SRC / f"{n}.csv", dtype=str)

    t = read("transfer")
    worst = [max(a, b, key=lambda v: float(v.rstrip("%"))) for a, b in zip(t["Rot. aleatoria"], t["Rot. barajada"])]
    write("transfer", ["Pair", r"Layers $(\ell_A,\ell_B)$", "Swaps", r"Rotated key (\%)", "Self-swap", "Worst control", "Retention"],
          [[p, c, n, r, s, w, k] for p, c, n, r, s, w, k in zip(t["Pareja"], t["Capas (ℓ_A, ℓ_B)"], t["Swaps"], t["Llave rotada"], t["Self-swap"], worst, t["Retención"])],
          "lcrcccc")

    r = read("rescue")
    write("rescue", ["Pair", "Failures", "Donor key", "Random rot.", "Shuffled rot.", "Noise", "No patch", r"Donor $-$ noise (pts)"],
          [[a, b, c.split(" ")[0], d, e, f, g, h] for a, b, c, d, e, f, g, h in zip(
              r["Pareja"], r["Fallos"], r["Llave del donante"], r["Rot. aleatoria"], r["Rot. barajada"], r["Ruido"], r["Sin parche"], r["Donante − ruido (puntos)"])],
          "lrcccccc")

    k = read("by_donor_knowledge")
    yes, no = k[k["El donante"] == "sabe"].reset_index(drop=True), k[k["El donante"] == "no sabe"].reset_index(drop=True)
    cov = read("donor_coverage")
    write("donor_knowledge",
          ["Pair", r"$n$ (share of failures)", "Donor key", "Noise", r"Donor $-$ noise", "Donor key", "Noise", r"Donor $-$ noise"],
          [[yes.at[i, "Pareja"], cov.at[i, "…que el donante sabe"], yes.at[i, "Llave del donante"], yes.at[i, "Ruido"], yes.at[i, "Donante − ruido (puntos)"],
            no.at[i, "Llave del donante"], no.at[i, "Ruido"], no.at[i, "Donante − ruido (puntos)"]] for i in range(len(yes))],
          "lccccccc",
          group=r" & \multicolumn{4}{c}{Failures where the donor knows the fact} & \multicolumn{3}{c}{Where it does not} \\ \cmidrule(lr){2-5} \cmidrule(lr){6-8}")

    rc = read("recipients")
    write("recipients", ["Recipient", "Accuracy", "Failures", "3-shot", "Paraphrase", r"Rank 1 of $\leq 50$", "Dark memories", "No-patch flips"],
          [[a, b, c, d, e, f, g, h] for a, b, c, d, e, f, g, h in zip(
              rc["Receptor"], rc["Exactitud"], rc["Fallos"], rc["3-shot"], rc["Paráfrasis"], rc["1.º entre ≤ 50"], rc["Memorias oscuras"], rc["Sin parche: fallo→acierto"])],
          "lccccccc")

    d = read("dark_memories_rescue")
    d = d[d["Subconjunto"] == "oscuras y el donante sabe"]
    write("dark_donor_knows", ["Pair", "$n$", "Donor key", "Random rot.", "Shuffled rot.", "Noise", r"Donor $-$ noise (pts)"],
          [[a, b, c, e, f, g, h] for a, b, c, e, f, g, h in zip(
              d["Pareja"], d["Fallos"], d["Llave del donante"], d["Rot. aleatoria"], d["Rot. barajada"], d["Ruido"], d["Donante − ruido (puntos)"])],
          "lrccccc")

    c = read("competitors")
    cost = read("cost")
    write("competitors", ["Pair", "Donor key", "Paraphrase", "3-shot", "Donor-key rescues", "also by a competitor", "Extra cost (donor key)"],
          [[a, b, p, s, n, m, x] for a, b, p, s, n, m, x in zip(
              c["Pareja"], c["Llave del donante"], c["Paráfrasis"], c["3-shot"], c["Rescates de la llave"],
              c["…que también logra paráfrasis o 3-shot"], cost["Costo extra, llave del donante"])],
          "lcccccc")

    for f in (SRC / "en").glob("*_with_14b.png"):
        shutil.copy2(f, FIGS / f.name)
    print("tablas en", OUT, "| figuras en", FIGS)


if __name__ == "__main__":
    main()
