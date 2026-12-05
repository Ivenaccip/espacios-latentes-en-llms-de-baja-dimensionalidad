"""Figures for the reports. Static PNGs; values also live in the CSV/JSON files."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# One hue for the thing being tested, neutral gray for references and controls.
BLUE = "#257de0"
GRAY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

LABELS = {
    "rotation": "Llave rotada del donante",
    "self_swap": "Llave propia del receptor (self-swap)",
    "random_rotation": "Control: rotación aleatoria",
    "shuffled_rotation": "Control: rotación barajada",
    "donor_key": "Llave rotada del donante",
    "noise": "Control: ruido de igual norma",
    "no_patch": "Control: sin parche",
}


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _titles(fig, title: str, subtitle: str) -> None:
    """Title block anchored to the figure's left edge, so long text never clips."""
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=10.5, color=TEXT, fontweight="bold")
    fig.text(0.012, 0.975 - 0.26 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=9, color=TEXT_2)


def _finish(fig, path: Path) -> Path:
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _bars(ax, names, values, lows, highs, highlight, xlabel) -> None:
    """Thin horizontal bars with a 95% CI whisker and the value at the tip."""
    y = np.arange(len(names))[::-1]
    values, lows, highs = (100 * np.asarray(v, dtype=float) for v in (values, lows, highs))
    colors = [BLUE if n in highlight else GRAY for n in names]
    ax.barh(y, values, height=0.42, color=colors, linewidth=0)
    ax.hlines(y, lows, highs, color=TEXT, linewidth=1.2)
    span = max(float(np.nanmax(highs)), 1.0)
    for yi, v, hi in zip(y, values, highs):
        ax.text(hi + 0.02 * span, yi, f"{v:.1f}%", va="center", ha="left", fontsize=9.5, color=TEXT)
    ax.set_yticks(y, [LABELS.get(n, n) for n in names], fontsize=9.5, color=TEXT)
    ax.set_xlim(0, span * 1.18)
    ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    _style(ax)


def plot_sweep(sweep: pd.DataFrame, depth_a: int, depth_b: int, path: Path, title: str, subtitle: str) -> Path:
    """Heatmap of validation transfer accuracy over the layer grid."""
    grid = sweep.pivot(index="layer_a", columns="layer_b", values="transfer_acc").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(max(6.4, 2.5 + 0.62 * grid.shape[1]), 1.9 + 0.5 * grid.shape[0]), dpi=150)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    im = ax.imshow(100 * grid.to_numpy(), cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(grid.shape[1]), [f"{l}\n{100 * l / depth_b:.0f}%" for l in grid.columns], fontsize=8.5)
    ax.set_yticks(range(grid.shape[0]), [f"{l}  ({100 * l / depth_a:.0f}%)" for l in grid.index], fontsize=8.5)
    ax.set_xlabel("Capa del receptor  l_B  (y % de profundidad)", fontsize=9.5, color=TEXT_2)
    ax.set_ylabel("Capa del donante  l_A", fontsize=9.5, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    r, c = np.unravel_index(np.nanargmax(grid.to_numpy()), grid.shape)
    best = 100 * grid.to_numpy()[r, c]
    ax.text(c, r, f"{best:.1f}%", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.08)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, length=0, labelsize=8.5)
    cb.ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    _titles(fig, title, subtitle)
    return _finish(fig, path)


def plot_transfer(metrics: dict, path: Path, title: str, subtitle: str) -> Path:
    names = ["rotation", "self_swap", "random_rotation", "shuffled_rotation"]
    ci = [metrics[n] for n in names]
    n_seeds = metrics.get("n_control_seeds", 1)
    seeds = f"\nControles: media de {n_seeds} semillas" if n_seeds > 1 else ""
    fig, ax = plt.subplots(figsize=(7.4, 2.9), dpi=150)
    _bars(
        ax, names, [c["estimate"] for c in ci], [c["ci_low"] for c in ci], [c["ci_high"] for c in ci],
        {"rotation"}, f"Exactitud de transferencia en test ({metrics['n_swaps']} swaps; línea = IC 95%){seeds}",
    )
    _titles(fig, title, subtitle)
    return _finish(fig, path)


def plot_rescue(metrics: dict, path: Path, title: str, subtitle: str) -> Path:
    names = [n for n in ("donor_key", "random_rotation", "shuffled_rotation", "noise", "no_patch") if n in metrics]
    ci = [metrics[n]["oracle"]["rescue_rate_ci"] for n in names]
    n_miss = metrics["donor_key"]["oracle"]["n_base_miss"]
    n_seeds = metrics.get("n_control_seeds", 1)
    seeds = f"\nControles: media de {n_seeds} semillas" if n_seeds > 1 else ""
    fig, ax = plt.subplots(figsize=(7.4, 2.0 + 0.3 * len(names)), dpi=150)
    _bars(
        ax, names, [c["estimate"] for c in ci], [c["ci_low"] for c in ci], [c["ci_high"] for c in ci],
        {"donor_key"},
        f"Tasa de rescate en test: fallo -> acierto, de {n_miss} fallos del receptor (línea = IC 95%){seeds}",
    )
    _titles(fig, title, subtitle)
    return _finish(fig, path)


def plot_advantage_by_pair(rows: list[dict], path: Path, title: str, subtitle: str, xlabel: str) -> Path:
    """One dot per pair with its 95% CI: a paired difference in percentage points.

    `rows`: [{"label", "estimate", "ci_low", "ci_high"}] in the order to draw.
    Intervals that exclude zero are drawn in blue, the rest in gray.
    """
    fig, ax = plt.subplots(figsize=(7.4, 1.5 + 0.48 * len(rows)), dpi=150)
    y = np.arange(len(rows))[::-1]
    lo_all = min(0.0, min(100 * r["ci_low"] for r in rows))
    hi_all = max(0.0, max(100 * r["ci_high"] for r in rows))
    span = hi_all - lo_all
    for yi, r in zip(y, rows):
        est, lo, hi = (100 * r[k] for k in ("estimate", "ci_low", "ci_high"))
        color = BLUE if lo > 0 or hi < 0 else GRAY
        ax.hlines(yi, lo, hi, color=color, linewidth=2.2)
        ax.plot([est], [yi], "o", color=color, markersize=6)
        ax.text(hi + 0.025 * span, yi, f"{est:+.1f}", va="center", ha="left", fontsize=9.5, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=0.9)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9.5, color=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(lo_all - 0.05 * span, hi_all + 0.14 * span)
    ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+g}" if v else "0")
    _style(ax)
    _titles(fig, title, subtitle)
    return _finish(fig, path)


def plot_dots_by_pair(rows: list[dict], series: list[tuple[str, str, str, str]], path: Path, title: str, subtitle: str, xlabel: str) -> Path:
    """One row per pair, one marker per method (values are fractions in [0, 1]).

    `series`: [(key in the row, legend label, marker, color)]. A thin line joins
    the smallest and largest value of each row.
    """
    fig, ax = plt.subplots(figsize=(7.4, 1.9 + 0.5 * len(rows)), dpi=150)
    y = np.arange(len(rows))[::-1]
    top = max(100 * r[k] for r in rows for k, *_ in series)
    for yi, r in zip(y, rows):
        vals = [100 * r[k] for k, *_ in series]
        ax.hlines(yi, min(vals), max(vals), color=GRID, linewidth=1.6, zorder=1)
    for key, label, marker, color in series:
        hollow = color == TEXT
        ax.scatter([100 * r[key] for r in rows], y, marker=marker, s=44, zorder=3, label=label,
                   facecolors="white" if hollow else color, edgecolors=color, linewidths=1.4)
    for yi, r in zip(y, rows):
        best_key = max(series, key=lambda s_: r[s_[0]])[0]
        first = series[0][0]
        ax.text(100 * r[best_key] + 0.02 * top, yi, f"{100 * r[best_key]:.1f}%", va="center", ha="left", fontsize=9, color=TEXT_2)
        if first != best_key:
            ax.text(100 * r[first], yi + 0.27, f"{100 * r[first]:.1f}%", va="bottom", ha="center", fontsize=9, color=BLUE)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9.5, color=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(0, top * 1.14)
    ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    _style(ax)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2 - 0.03 * (5 - len(rows))), ncol=min(4, len(series)), frameon=False,
                    fontsize=9, handletextpad=0.3, columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(TEXT_2)
    _titles(fig, title, subtitle)
    return _finish(fig, path)


def plot_layers(cells: pd.DataFrame, ref: tuple[int, int], la_grid: list[int], lb_grid: list[int],
                depth_a: int, depth_b: int, path: Path, title: str, subtitle: str) -> Path:
    """Three heatmaps over the layer grid, measured on test: the map refitted at
    each cell, the rotation frozen at the reference cell (outlined), and the
    share of the refit hits that the frozen rotation keeps. `cells` has one row
    per measured cell (layer_a, layer_b, refit, frozen_rotation, retention, as
    fractions); the cells left out of the test stage stay blank."""
    panels = [("refit", "Mapa reajustado en cada celda"), ("frozen_rotation", "Giro congelado de la referencia"),
              ("retention", "Retención: congelado / reajustado")]
    rows, cols = sorted(la_grid, reverse=True), sorted(lb_grid)
    grids = [100 * cells.pivot(index="layer_a", columns="layer_b", values=c).reindex(index=rows, columns=cols).to_numpy()
             for c, _ in panels]
    n_a, n_b = len(rows), len(cols)
    top = max(float(np.nanmax(g)) for g in grids[:2])
    height = 2.9 + 0.5 * n_a
    fig, axes = plt.subplots(1, 3, figsize=(max(12.5, 3.2 + 3 * 0.9 * n_b), height), dpi=150, sharey=True)
    blue = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad="#f7f7f7")
    gray = LinearSegmentedColormap.from_list("seq_gray", ["#ededed", "#5c5c5c"]).with_extremes(bad="#f7f7f7")
    for k, (ax, v, (_, name)) in enumerate(zip(axes, grids, panels)):
        ratio = k == 2
        lo, hi = (50.0, 100.0) if ratio else (0.0, top)
        ax.imshow(np.ma.masked_invalid(v), cmap=gray if ratio else blue, aspect="auto", vmin=lo, vmax=hi)
        ax.set_title(name, fontsize=9.5, color=TEXT, loc="left", pad=8)
        ax.set_xticks(range(n_b), [f"{l}\n{100 * l / depth_b:.0f}%" for l in cols], fontsize=8.5)
        ax.set_yticks(range(n_a), [f"{l}  ({100 * l / depth_a:.0f}%)" for l in rows], fontsize=8.5)
        ax.set_xlabel("Capa del receptor  l_B  (y % de profundidad)", fontsize=9.5, color=TEXT_2)
        ax.tick_params(colors=TEXT_2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, n_b), minor=True)
        ax.set_yticks(np.arange(-0.5, n_a), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for r in range(n_a):
            for c in range(n_b):
                if np.isfinite(v[r, c]):
                    dark = (v[r, c] - lo) > 0.55 * (hi - lo)
                    ax.text(c, r, f"{v[r, c]:.0f}", ha="center", va="center", fontsize=8.5,
                            color="white" if dark else TEXT)
        r0, c0 = rows.index(ref[0]), cols.index(ref[1])
        for color, width in ((TEXT, 3.4), ("white", 1.4)):  # readable on light and dark cells
            ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), 1, 1, fill=False, edgecolor=color, linewidth=width))
    axes[0].set_ylabel("Capa del donante  l_A", fontsize=9.5, color=TEXT_2)
    fig.text(0.012, 0.012, "Números: % de swaps de test que aciertan (azul) y % de esos aciertos que conserva el giro "
             "congelado (gris). Recuadro: celda de referencia. En blanco: celdas que no se midieron en test.",
             ha="left", va="bottom", fontsize=8, color=TEXT_2)
    _titles(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0.35 / height, 1, 1 - 0.6 / height), w_pad=1.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
