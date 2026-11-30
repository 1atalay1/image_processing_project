"""Shared plotting style and small helpers (matplotlib, light surface, validated categorical palette).

Colours follow the *entity*: a method keeps its colour in every figure. Text never wears a series colour; values and
labels use ink tokens. Contrast of yellow / aqua / magenta on white is below 3:1, so every chart that uses them
prints values at the mark and the numbers are also written to CSV/Markdown tables.
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, INK, INK2, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
       "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div_red_blue", ["#e34948", "#f0efec", "#2a78d6"])

# domain colours (used only in charts that compare domains)
DOMAIN_COLORS = {"in": CAT[0], "cross": CAT[1]}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2.0,
    })


setup()


def method_color(name: str) -> str:
    """Fixed colour per method family (entity -> colour; never by rank)."""
    if name == "baseline":
        return CAT[0]
    if name == "smartphone_aug":
        return CAT[1]
    if name.startswith("ft_smartphone") or name.startswith("ft_aug"):
        return CAT[4]
    if name.startswith("ft"):
        return CAT[2]
    if name.startswith("dann_smartphone") or name.startswith("dann_aug"):
        return CAT[5]
    if name.startswith("dann"):
        return CAT[3]
    return CAT[6]


def method_label(name: str) -> str:
    m = re.match(r"ft_(?P<init>baseline|smartphone_aug)_k(?P<k>\w+)", name)
    if m:
        k = "all" if m["k"] == "all" else f"k={m['k']}"
        return f"{'Fine-tune' if m['init'] == 'baseline' else 'Aug + fine-tune'} ({k})"
    m = re.fullmatch(r"dann(?P<aug>_smartphone_aug)?(?:_(?P<tag>.+))?", name)
    if m:
        tag = re.sub(r"^l(\d*\.?\d+)$", r"λ = \1", m["tag"] or "")  # "_l0.1" -> "λ = 0.1"
        return "DANN" + (" + smartphone aug." if m["aug"] else "") + (f" ({tag})" if tag else "")
    return {"baseline": "Baseline (ISIC only)", "smartphone_aug": "Smartphone aug."}.get(name, name)


def is_sensitivity_run(name: str) -> bool:
    """A tagged DANN run (e.g. dann_l0.1): a sensitivity check next to the pre-specified settings, not a method of its
    own, so it is never picked as "best" and stays out of the main comparison."""
    return name.startswith("dann") and name not in ("dann", "dann_smartphone_aug")


def style_axes(ax, grid: str = "y"):
    ax.grid(False)
    if grid in ("y", "both"):
        ax.yaxis.grid(True)
    if grid in ("x", "both"):
        ax.xaxis.grid(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def savefig(fig, path, dpi: int = 160):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _text_on(rgba) -> str:
    r, g, b = rgba[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#ffffff" if lum < 0.5 else INK


def heatmap(ax, mat, row_labels, col_labels, vmin=None, vmax=None, cmap=SEQ_CMAP, fmt="{:.2f}", cbar_label=None,
            fig=None):
    mat = np.asarray(mat, dtype=float)
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    norm = im.norm
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color=_text_on(cmap(norm(v))))
    if cbar_label and fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(cbar_label, color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0)
    return im


def confusion_png(cm, classes, path, title="", normalize=True):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    heatmap(ax, norm, classes, classes, vmin=0, vmax=1 if normalize else None,
            fmt="{:.2f}" if normalize else "{:.0f}", cbar_label="row-normalised (recall)" if normalize else "count", fig=fig)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    savefig(fig, path)
