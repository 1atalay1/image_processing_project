"""Aggregate all finished runs into the tables and figures of the study.

    python -m domainshift.report --runs_dir runs --prep_dir prep

Outputs in ``<runs_dir>/report`` (or --out_dir)
    dataset_summary.json         class counts per split / fold, lesion-id coverage, leakage check
    splits_isic.csv, splits_pad.csv   image id, class, group (lesion / patient) and split / fold of every image
    table_domain_gap.csv         in-domain (ISIC test) vs cross-domain (PAD-UFES-20) for the source-only models
    table_gap_per_class.csv      the same, per class recall
    table_methods.csv            every method on the same PAD-UFES-20 images, paired CI vs baseline, % of gap recovered
    table_per_class_recall.csv   per-class recall of every method
    table_pairwise.csv           paired differences between methods (augmentation start vs baseline start, fine-tuning
                                 vs augmentation alone, DANN sensitivity runs vs the pre-specified DANN)
    table_per_seed.csv           the metrics of every method for each training seed (only with several seeds)
    results.md / results.json    the same numbers as Markdown / JSON
    fig_*.png                    figures

Evaluation protocol
-------------------
* Source-only models (baseline, smartphone_aug) never see target data, so they are evaluated zero-shot on all of
  PAD-UFES-20 for the domain-gap table.
* Fine-tuned and DANN models are trained per PAD-UFES-20 fold and evaluated on that fold's held-out *patients*. The
  method comparison therefore uses the PAD-UFES-20 images of the folds that exist for every method (out-of-fold
  predictions); the baseline is restricted to the same images so all rows are comparable.
* 95% CIs are patient-level (cluster) bootstrap percentile intervals; differences to the baseline are *paired*
  (same resamples). With several seeds the metric is the mean over seeds and ``sd`` is the std across seeds.
  A difference between two methods uses the seeds both have, so a one-seed sensitivity run is compared with that seed.
"""
from __future__ import annotations

import argparse
import json
import re
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from . import plots
from .labels import CLASSES
from .metrics import (bootstrap_samples, ci95, confusion, group_confusions, make_group_index, metrics_from_cm)
from .plots import CAT, DOMAIN_COLORS, INK, INK2, MUTED, is_sensitivity_run, plt
from .protocol import is_outdated

K = len(CLASSES)
METRICS = [("balanced_acc", "Balanced accuracy"), ("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")]


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
@dataclass
class Run:
    name: str
    seed: int
    fold: int | None
    dir: Path
    cfg: dict


def load_runs(runs_dir) -> list[Run]:
    runs = []
    for p in sorted(Path(runs_dir).glob("seed*/*/config.json")):
        d = p.parent
        if not (d / "done.json").exists():
            continue
        cfg = json.loads(p.read_text())
        runs.append(Run(cfg["name"], int(cfg["seed"]), cfg.get("fold"), d, cfg))
    return runs


def sort_key(name: str):
    if name == "baseline":
        return (0, 0.0, name)
    if name == "smartphone_aug":
        return (1, 0.0, name)
    m = re.match(r"ft_(baseline|smartphone_aug)_k(.+)", name)
    if m:
        k = 1e9 if m.group(2) == "all" else float(m.group(2))
        return (2 if m.group(1) == "baseline" else 3, k, name)
    if name.startswith("dann"):
        return (4, 0.0, name)
    return (9, 0.0, name)


_NPZ: dict = {}


def load_npz(path) -> dict:
    """Prediction file, rows sorted by cache index so that models are aligned image by image."""
    path = str(path)
    if path not in _NPZ:
        z = np.load(path, allow_pickle=False)
        order = np.argsort(z["idx"])
        _NPZ[path] = {k: z[k][order] for k in ("probs", "y", "idx", "ids", "groups")}
    return _NPZ[path]


def pad_probs(runs: list[Run], common_idx: np.ndarray) -> np.ndarray:
    """Probabilities for ``common_idx`` from either one global run or the per-fold runs of one (name, seed)."""
    zs = [load_npz(r.dir / ("preds_pad_all.npz" if r.fold is None else f"preds_pad_fold{r.fold}.npz")) for r in runs]
    idx = np.concatenate([z["idx"] for z in zs])
    probs = np.concatenate([z["probs"] for z in zs])
    order = np.argsort(idx)
    idx, probs = idx[order], probs[order]
    pos = np.searchsorted(idx, common_idx)
    if (pos >= len(idx)).any() or not (idx[np.clip(pos, 0, len(idx) - 1)] == common_idx).all():
        raise RuntimeError(f"run '{runs[0].name}' (seed {runs[0].seed}) lacks predictions for some images")
    return probs[pos]


def mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return float(np.nanmean(a)), (float(np.nanstd(a, ddof=1)) if len(a) > 1 else float("nan"))


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "-" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v, nd) for v in r) + " |")
    return "\n".join(lines)


def with_ci(v, lo, hi, nd=3, pct=False):
    s = 100 if pct else 1
    return f"{v * s:.{nd}f} [{lo * s:.{nd}f}, {hi * s:.{nd}f}]"


# --------------------------------------------------------------------------------------
# Domain gap (source-only models)
# --------------------------------------------------------------------------------------
def domain_gap(by, n_boot):
    out = {}
    for name in ("baseline", "smartphone_aug"):
        if name not in by:
            continue
        in_cms, cross_cms, in_m, cross_m = [], [], [], []
        for s in sorted(by[name]):
            r = by[name][s][0]
            zi, zp = load_npz(r.dir / "preds_isic_test.npz"), load_npz(r.dir / "preds_pad_all.npz")
            gi_i, gi_p = make_group_index(zi["groups"]), make_group_index(zp["groups"])
            in_cms.append(group_confusions(zi["y"], zi["probs"].argmax(1), zi["groups"], gi_i))
            cross_cms.append(group_confusions(zp["y"], zp["probs"].argmax(1), zp["groups"], gi_p))
            in_m.append(metrics_from_cm(in_cms[-1].sum(0)))
            cross_m.append(metrics_from_cm(cross_cms[-1].sum(0)))
        # seed 0 gives the cross-domain samples the same patient resamples as the method comparison, so both sections
        # report identical intervals; the in-domain resamples are drawn independently (different images).
        si, sc = bootstrap_samples(in_cms, n_boot, seed=1), bootstrap_samples(cross_cms, n_boot, seed=0)
        out[name] = dict(in_m=in_m, cross_m=cross_m, in_ci=ci95(si), cross_ci=ci95(sc),
                         gap={k: si[k] - sc[k] for k in si}, in_cm=sum(c.sum(0) for c in in_cms),  # pooled over seeds
                         cross_cm=sum(c.sum(0) for c in cross_cms),
                         n_in=int(in_cms[0].sum()), n_cross=int(cross_cms[0].sum()), seeds=sorted(by[name]))
    return out


def gap_tables(gap):
    rows, crow = [], []
    for name, g in gap.items():
        for key, label in METRICS:
            iv, _ = mean_sd([m[key] for m in g["in_m"]])
            cv, _ = mean_sd([m[key] for m in g["cross_m"]])
            lo, hi = np.nanpercentile(g["gap"][key], [2.5, 97.5])
            rows.append({"model": plots.method_label(name), "metric": label,
                         "in_domain": iv, "in_lo": g["in_ci"][key][0], "in_hi": g["in_ci"][key][1],
                         "cross_domain": cv, "cross_lo": g["cross_ci"][key][0], "cross_hi": g["cross_ci"][key][1],
                         "gap_abs": iv - cv, "gap_lo": lo, "gap_hi": hi,
                         "gap_rel_pct": 100 * (iv - cv) / iv if iv else np.nan})
            if len(g["seeds"]) > 1:  # spread across training seeds
                rows[-1].update(in_sd=mean_sd([m[key] for m in g["in_m"]])[1],
                                cross_sd=mean_sd([m[key] for m in g["cross_m"]])[1])
        irec = np.nanmean([m["recall"] for m in g["in_m"]], 0)
        crec = np.nanmean([m["recall"] for m in g["cross_m"]], 0)
        lo, hi = np.nanpercentile(g["gap"]["recall"], [2.5, 97.5], axis=0)
        for c in range(K):
            crow.append({"model": plots.method_label(name), "class": CLASSES[c], "n_in_domain": g["in_m"][0]["support"][c],
                         "n_cross_domain": g["cross_m"][0]["support"][c], "recall_in_domain": irec[c],
                         "recall_cross_domain": crec[c], "drop": irec[c] - crec[c], "drop_lo": lo[c], "drop_hi": hi[c]})
    return pd.DataFrame(rows), pd.DataFrame(crow)


# --------------------------------------------------------------------------------------
# Method comparison on the shared PAD-UFES-20 images
# --------------------------------------------------------------------------------------
def common_images(by, pad_df):
    fold_sets = [{r.fold for r in rs} for seeds in by.values() for rs in seeds.values() if rs[0].fold is not None]
    if not fold_sets:
        return pad_df["idx"].to_numpy(), list(range(int(pad_df["fold"].max()) + 1))
    folds = sorted(set.intersection(*fold_sets))
    if not folds:
        raise SystemExit("no PAD-UFES-20 fold is shared by all fold-wise runs; run the missing folds")
    return np.sort(pad_df.loc[pad_df["fold"].isin(folds), "idx"].to_numpy()), folds


def method_results(by, pad_df, common_idx, n_boot):
    sub = pad_df.set_index("idx").loc[common_idx]
    y = sub["label_idx"].to_numpy()
    groups = np.asarray(sub["group"].astype(str).tolist(), dtype=str)
    gi = make_group_index(groups)
    res = {}
    for name in sorted(by, key=sort_key):
        seeds = sorted(by[name])
        cms, mets, isic = [], [], []
        for s in seeds:
            pred = pad_probs(by[name][s], common_idx).argmax(1)
            cms.append(group_confusions(y, pred, groups, gi))
            mets.append(metrics_from_cm(cms[-1].sum(0)))
            for r in by[name][s]:
                z = load_npz(r.dir / "preds_isic_test.npz")
                isic.append(metrics_from_cm(confusion(z["y"], z["probs"].argmax(1))))
        res[name] = dict(seeds=seeds, cms=cms, mets=mets, isic=isic, ci=ci95(bootstrap_samples(cms, n_boot, seed=0)))
    base = res.get("baseline")
    if base is not None:
        for name, r in res.items():
            if name != "baseline":
                r["vs_base"] = paired_difference(r, base, n_boot)
    return res, y, groups


def shared_seeds(a: dict, b: dict) -> tuple[list[int], list[int]]:
    """Positions in a["seeds"] and b["seeds"] of the seeds both have (all of them if they share none), so that a
    difference compares like with like, e.g. a one-seed sensitivity run with the same seed of the other method."""
    common = [s for s in a["seeds"] if s in b["seeds"]]
    if not common:
        return list(range(len(a["seeds"]))), list(range(len(b["seeds"])))
    return [a["seeds"].index(s) for s in common], [b["seeds"].index(s) for s in common]


def paired_difference(a: dict, b: dict, n_boot: int) -> dict:
    """a - b on the shared seeds: differences of the means and paired cluster-bootstrap 95% intervals."""
    ia, ib = shared_seeds(a, b)
    ci = ci95(bootstrap_samples([a["cms"][i] for i in ia], n_boot, seed=0, baseline_cms=[b["cms"][i] for i in ib]))
    diff = {key: mean_sd([a["mets"][i][key] for i in ia])[0] - mean_sd([b["mets"][i][key] for i in ib])[0]
            for key in ("balanced_acc", "macro_f1")}
    return {"diff": diff, "ci": ci, "seeds": [a["seeds"][i] for i in ia]}


def method_tables(res, in_domain_ba):
    rows, prow = [], []
    base = res.get("baseline")
    base_ba = mean_sd([m["balanced_acc"] for m in base["mets"]])[0] if base else np.nan
    for name, r in res.items():
        ba, ba_sd = mean_sd([m["balanced_acc"] for m in r["mets"]])
        f1, f1_sd = mean_sd([m["macro_f1"] for m in r["mets"]])
        acc, _ = mean_sd([m["accuracy"] for m in r["mets"]])
        row = {"method": plots.method_label(name), "run": name, "n_seeds": len(r["seeds"]),
               "ba": ba, "ba_lo": r["ci"]["balanced_acc"][0], "ba_hi": r["ci"]["balanced_acc"][1], "ba_sd": ba_sd,
               "f1": f1, "f1_lo": r["ci"]["macro_f1"][0], "f1_hi": r["ci"]["macro_f1"][1], "f1_sd": f1_sd,
               "acc": acc}
        if "vs_base" in r:
            d = r["vs_base"]
            row.update(d_ba=d["diff"]["balanced_acc"], d_ba_lo=d["ci"]["balanced_acc"][0],
                       d_ba_hi=d["ci"]["balanced_acc"][1], d_f1=d["diff"]["macro_f1"],
                       d_f1_lo=d["ci"]["macro_f1"][0], d_f1_hi=d["ci"]["macro_f1"][1])
            denom = in_domain_ba - base_ba
            row["gap_recovered_pct"] = 100 * d["diff"]["balanced_acc"] / denom if denom > 1e-9 else np.nan
        row["isic_test_ba"] = mean_sd([m["balanced_acc"] for m in r["isic"]])[0]
        row["isic_test_f1"] = mean_sd([m["macro_f1"] for m in r["isic"]])[0]
        rows.append(row)
        rec = np.nanmean([m["recall"] for m in r["mets"]], 0)
        prow.append({"method": plots.method_label(name), "run": name, **{c: rec[i] for i, c in enumerate(CLASSES)},
                     "macro (BA)": ba})
    return pd.DataFrame(rows), pd.DataFrame(prow)


def pairwise_table(res, n_boot) -> pd.DataFrame:
    """Paired differences A - B (same patient resamples, shared seeds) behind the statements that are not 'versus the
    baseline': starting fine-tuning from the augmentation model instead of the baseline, fine-tuning against
    augmentation alone, and every DANN sensitivity run against the pre-specified DANN."""
    pairs = []
    for name in sorted(res, key=sort_key):
        m = re.match(r"ft_(baseline|smartphone_aug)_k(.+)", name)
        if m:
            if m.group(1) == "smartphone_aug" and f"ft_baseline_k{m.group(2)}" in res:
                pairs.append((name, f"ft_baseline_k{m.group(2)}"))
            if "smartphone_aug" in res:
                pairs.append((name, "smartphone_aug"))
        elif is_sensitivity_run(name):
            main_run = "dann_smartphone_aug" if name.startswith("dann_smartphone_aug") else "dann"
            if main_run in res:
                pairs.append((name, main_run))
    rows = []
    for a, b in pairs:
        d = paired_difference(res[a], res[b], n_boot)
        row = {"run_a": a, "run_b": b}
        for key, short in (("balanced_acc", "ba"), ("macro_f1", "f1")):
            row.update({f"d_{short}": d["diff"][key], f"d_{short}_lo": d["ci"][key][0],
                        f"d_{short}_hi": d["ci"][key][1]})
        row["seeds"] = " ".join(map(str, d["seeds"]))
        rows.append(row)
    return pd.DataFrame(rows)


def per_seed_table(res) -> pd.DataFrame:
    """PAD-UFES-20 metrics of every method for each training seed (the variation that the bootstrap does not cover)."""
    return pd.DataFrame([{"run": name, "seed": s, "ba": m["balanced_acc"], "f1": m["macro_f1"], "acc": m["accuracy"]}
                         for name, r in res.items() for s, m in zip(r["seeds"], r["mets"])])


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _bar_labels(ax, xs, tops, vals, fs=8.5, fmt_="{:.2f}"):
    for x, t, v in zip(xs, tops, vals):
        if not np.isnan(v):
            ax.text(x, t + 0.012, fmt_.format(v), ha="center", va="bottom", fontsize=fs, color=INK)


def fig_class_distribution(isic_df, pad_df, path):
    isic_share = isic_df["label"].value_counts(normalize=True).reindex(CLASSES).fillna(0) * 100
    pad_share = pad_df["label"].value_counts(normalize=True).reindex(CLASSES).fillna(0) * 100
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x, w = np.arange(K), 0.36
    ax.bar(x - w / 2, isic_share, w - 0.03, color=DOMAIN_COLORS["in"], label=f"ISIC 2019 (n={len(isic_df)})", zorder=3)
    ax.bar(x + w / 2, pad_share, w - 0.03, color=DOMAIN_COLORS["cross"], label=f"PAD-UFES-20 (n={len(pad_df)})", zorder=3)
    for xs, vals in ((x - w / 2, isic_share), (x + w / 2, pad_share)):
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("share of images (%)")
    ax.set_title("Class prior differs between the two domains")
    plots.style_axes(ax)
    ax.legend(loc="upper right")
    plots.savefig(fig, path)


def fig_domain_gap(g, name, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1, 1.7]})
    w = 0.34
    x = np.arange(len(METRICS))
    for off, dom, key_m, key_ci, lab in ((-w / 2, "in", "in_m", "in_ci", "In-domain (ISIC test)"),
                                          (w / 2, "cross", "cross_m", "cross_ci", "Cross-domain (PAD-UFES-20)")):
        vals = np.array([mean_sd([m[k] for m in g[key_m]])[0] for k, _ in METRICS])
        lo = np.array([g[key_ci][k][0] for k, _ in METRICS])
        hi = np.array([g[key_ci][k][1] for k, _ in METRICS])
        a1.bar(x + off, vals, w - 0.03, color=DOMAIN_COLORS[dom], label=lab, zorder=3)
        a1.errorbar(x + off, vals, yerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=3, zorder=4)
        _bar_labels(a1, x + off, hi, vals)
    a1.set_xticks(x, [m.replace(" ", "\n") if " " in m else m for _, m in METRICS])
    a1.set_ylim(0, 1.12)
    a1.set_title(f"{plots.method_label(name)}: performance drop")
    plots.style_axes(a1)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.5)

    w = 0.36
    x = np.arange(K)
    for off, dom, key_m, key_ci, lab in ((-w / 2, "in", "in_m", "in_ci", "In-domain"), (w / 2, "cross", "cross_m", "cross_ci", "Cross-domain")):
        vals = np.nanmean([m["recall"] for m in g[key_m]], 0)
        lo, hi = np.array(g[key_ci]["recall"][0]), np.array(g[key_ci]["recall"][1])
        a2.bar(x + off, vals, w - 0.03, color=DOMAIN_COLORS[dom], label=lab, zorder=3)
        a2.errorbar(x + off, vals, yerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=2.5, zorder=4)
        _bar_labels(a2, x + off, np.nan_to_num(hi, nan=0.0), vals, fs=8)
    sup = g["cross_m"][0]["support"]
    a2.set_xticks(x, [f"{c}\n(n={s})" for c, s in zip(CLASSES, sup)])
    a2.set_ylim(0, 1.1)
    a2.set_ylabel("recall")
    a2.set_title("Per-class recall (n = PAD-UFES-20 images)")
    plots.style_axes(a2)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    plots.savefig(fig, path)


def fig_methods(res, ref_ba, ref_f1, path):
    names = list(res)
    n = len(names)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.5 * n + 2.0), sharey=True)
    for ax, (key, title, ref) in zip(axes, (("balanced_acc", "Balanced accuracy", ref_ba), ("macro_f1", "Macro-F1", ref_f1))):
        vals = np.array([mean_sd([m[key] for m in res[nm]["mets"]])[0] for nm in names])
        lo = np.array([res[nm]["ci"][key][0] for nm in names])
        hi = np.array([res[nm]["ci"][key][1] for nm in names])
        y = np.arange(n)
        ax.barh(y, vals, height=0.52, color=[plots.method_color(nm) for nm in names], zorder=3)
        ax.errorbar(vals, y, xerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], fmt="none", ecolor=INK2,
                    elinewidth=1, capsize=3, zorder=4)
        for yi, v, h in zip(y, vals, hi):
            ax.text(h + 0.012, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
        if not np.isnan(ref):
            ax.axvline(ref, color=INK2, lw=1, zorder=2)
            right = ref > 0.6
            ax.text(ref - 0.005 if right else ref + 0.005, 1.0, "in-domain (ISIC test, baseline)",
                    transform=ax.get_xaxis_transform(), ha="right" if right else "left", va="bottom", fontsize=8, color=INK2)
        ax.set_xlim(0, 1.0)
        ax.set_title(title, pad=16)
        plots.style_axes(ax, "x")
    axes[0].set_yticks(np.arange(n), [plots.method_label(nm) for nm in names])
    axes[0].invert_yaxis()
    plots.savefig(fig, path)


def fig_per_class(res, path):
    names = list(res)
    rec = np.array([np.nanmean([m["recall"] for m in res[nm]["mets"]], 0) for nm in names])
    labels = [plots.method_label(nm) for nm in names]
    fig, axes = plt.subplots(1, 2 if "baseline" in res else 1, figsize=(12.5 if "baseline" in res else 6.5, 0.45 * len(names) + 1.8),
                             sharey=True, squeeze=False)
    plots.heatmap(axes[0, 0], rec, labels, CLASSES, vmin=0, vmax=1, fmt="{:.2f}", cbar_label="recall", fig=fig)
    axes[0, 0].set_title("Per-class recall on PAD-UFES-20")
    if "baseline" in res:
        d = rec - rec[names.index("baseline")]
        lim = max(0.05, np.nanmax(np.abs(d)))
        plots.heatmap(axes[0, 1], d, labels, CLASSES, vmin=-lim, vmax=lim, cmap=plots.DIV_CMAP, fmt="{:+.2f}",
                      cbar_label="recall - baseline recall", fig=fig)
        axes[0, 1].set_title("Change relative to the baseline")
    plots.savefig(fig, path)


def fig_finetune_curve(res, ref_ba, path):
    series = defaultdict(dict)
    for nm in res:
        m = re.match(r"ft_(baseline|smartphone_aug)_k(.+)", nm)
        if m:
            series[m.group(1)][m.group(2)] = nm
    if not series:
        return False
    sizes = sorted({s for d in series.values() for s in d}, key=lambda s: 1e9 if s == "all" else float(s))
    xs = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for init, color in (("baseline", CAT[2]), ("smartphone_aug", CAT[4])):
        if init not in series:
            continue
        pts = [(i, series[init][s]) for i, s in enumerate(sizes) if s in series[init]]
        v = np.array([mean_sd([m["balanced_acc"] for m in res[nm]["mets"]])[0] for _, nm in pts])
        lo = np.array([res[nm]["ci"]["balanced_acc"][0] for _, nm in pts])
        hi = np.array([res[nm]["ci"]["balanced_acc"][1] for _, nm in pts])
        px = np.array([i for i, _ in pts])
        ax.fill_between(px, lo, hi, color=color, alpha=0.12, lw=0)
        ax.plot(px, v, color=color, marker="o", ms=6, mec="white", mew=1.5,
                label="fine-tune from baseline" if init == "baseline" else "fine-tune from smartphone-aug model")
    for nm, color, lab in (("baseline", CAT[0], "baseline (no target data)"), ("smartphone_aug", CAT[1], "smartphone augmentation"),
                           ("dann", CAT[3], "DANN (unlabeled target)")):
        if nm in res:
            ax.axhline(mean_sd([m["balanced_acc"] for m in res[nm]["mets"]])[0], color=color, lw=1.6, label=lab)
    if not np.isnan(ref_ba):
        ax.axhline(ref_ba, color=INK2, lw=1, ls=(0, (1, 2)), label="baseline in-domain (ISIC test)")
    ax.set_xticks(xs, ["all pool\nimages" if s == "all" else f"k={s}" for s in sizes])
    ax.set_xlim(-0.45, len(sizes) - 0.55)
    ax.set_xlabel("labeled PAD-UFES-20 images per class used for fine-tuning")
    ax.set_ylabel("balanced accuracy on held-out patients")
    ax.set_title("Recovery vs. amount of labeled target data")
    plots.style_axes(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
    plots.savefig(fig, path)
    return True


def fig_confusions(panels, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4.2), squeeze=False)
    for ax, (title, cm) in zip(axes[0], panels):
        cm = np.asarray(cm, float)
        plots.heatmap(ax, cm / np.clip(cm.sum(1, keepdims=True), 1, None), CLASSES, CLASSES, vmin=0, vmax=1, fmt="{:.2f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("predicted")
    axes[0, 0].set_ylabel("true (row-normalised = recall)")
    plots.savefig(fig, path)


def fig_training_curves(runs, path):
    def first(name, seed=None):
        c = [r for r in runs if r.name == name and (seed is None or r.seed == seed)]
        return sorted(c, key=lambda r: (r.seed, r.fold if r.fold is not None else -1))[0] if c else None

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    ok = False
    for name in ("baseline", "smartphone_aug"):
        r = first(name)
        if r is None or not (r.dir / "history.csv").exists():
            continue
        h = pd.read_csv(r.dir / "history.csv")
        a1.plot(h["epoch"], h["isic_val_ba"], color=plots.method_color(name), label=f"{plots.method_label(name)} - ISIC validation")
        a1.plot(h["epoch"], h["pad_all_ba"], color=plots.method_color(name), ls=(0, (4, 3)), label=f"{plots.method_label(name)} - PAD-UFES-20")
        ok = True
    a1.set_title("Source-only models (PAD curve: monitoring only)")
    a1.set_xlabel("epoch")
    a1.set_ylabel("balanced accuracy")
    plots.style_axes(a1)
    a1.xaxis.set_major_locator(MaxNLocator(integer=True))
    a1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    shown_fold = None
    for name in sorted({r.name for r in runs if r.name.startswith("dann") and not is_sensitivity_run(r.name)}):
        r = first(name)
        h = pd.read_csv(r.dir / "history.csv")
        c = plots.method_color(name)
        shown_fold = r.fold
        a2.plot(h["epoch"], h["isic_val_ba"], color=c, label=f"{plots.method_label(name)} - ISIC validation")
        a2.plot(h["epoch"], h["pad_test_fold_ba"], color=c, ls=(0, (4, 3)), label=f"{plots.method_label(name)} - PAD held-out fold")
        a2.plot(h["epoch"], h["dom_acc"], color=INK2, lw=1.4, ls=(0, (1, 2)),
                label=f"{plots.method_label(name)} - domain discriminator accuracy")
        ok = True
    a2.axhline(0.5, color=MUTED, lw=0.8)
    a2.set_title(f"DANN, fold {shown_fold} (discriminator accuracy ~0.5 = aligned)" if shown_fold is not None else "DANN")
    a2.set_xlabel("epoch")
    plots.style_axes(a2)
    a2.xaxis.set_major_locator(MaxNLocator(integer=True))
    a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    if ok:
        plots.savefig(fig, path)
    else:
        plt.close(fig)
    return ok


# --------------------------------------------------------------------------------------
# Data and splits
# --------------------------------------------------------------------------------------
def dataset_summary(isic_df: pd.DataFrame, pad_df: pd.DataFrame, out: Path) -> dict:
    """Class counts per split / fold, lesion-id coverage and a leakage check, from the manifests of ``prepare.py``."""
    info = {}
    for key, df, col, order, grouping in (("isic", isic_df, "split", ["train", "val", "test"], "lesion"),
                                          ("pad", pad_df, "fold", sorted(pad_df["fold"].unique()), "patient")):
        table = pd.crosstab(df["label"], df[col]).reindex(index=CLASSES, columns=order).fillna(0).astype(int)
        info[key] = {"n_images": int(len(df)), "n_groups": int(df["group"].nunique()), "grouped_by": grouping,
                     "groups_in_more_than_one_partition": int((df.groupby("group")[col].nunique() > 1).sum()),
                     "partitions": [str(c) for c in order],
                     "counts": {c: [int(v) for v in table.loc[c]] for c in CLASSES}}
        cols = ["image_id", "label", "group", col]
        df[cols].to_csv(out / f"splits_{key}.csv", index=False)
    # prepare.py gives an ISIC image without a lesion_id its own group, named "img::<id>"
    info["isic"]["images_without_lesion_id"] = int(isic_df["group"].astype(str).str.startswith("img::").sum())
    (out / "dataset_summary.json").write_text(json.dumps(info, indent=2))
    return info


def dataset_markdown(info: dict) -> list[str]:
    md = ["## 0. Data and splits", ""]
    for key, title in (("isic", "ISIC 2019 (source, dermoscopy)"), ("pad", "PAD-UFES-20 (target, smartphone)")):
        d = info[key]
        head = [f"fold {p}" if key == "pad" else p for p in d["partitions"]]
        t = pd.DataFrame([[c, *d["counts"][c], sum(d["counts"][c])] for c in CLASSES], columns=["class", *head, "total"])
        t.loc[len(t)] = ["total", *[int(t[h].sum()) for h in head], int(t["total"].sum())]
        extra = (f" {d['images_without_lesion_id']} images ({100 * d['images_without_lesion_id'] / d['n_images']:.1f}%) have "
                 "no lesion_id and form single-image groups." if key == "isic" else "")
        md += [f"### {title}", "",
               f"{d['n_images']} images in {d['n_groups']} {d['grouped_by']} groups. Groups present in more than one "
               f"partition: **{d['groups_in_more_than_one_partition']}**.{extra}", "", md_table(t), ""]
    return md


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def _safe(label, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:  # noqa: BLE001 - one broken figure must not stop the report
        print(f"[warn] {label} failed:\n{traceback.format_exc()}")
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args(argv)

    out = Path(args.out_dir) if args.out_dir else Path(args.runs_dir) / "report"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"no finished runs under {args.runs_dir}")
    pad_df = pd.read_csv(Path(args.prep_dir) / "pad_manifest.csv")
    isic_df = pd.read_csv(Path(args.prep_dir) / "isic_manifest.csv")
    by = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by[r.name][r.seed].append(r)
    print(f"{len(runs)} finished runs: " + ", ".join(f"{n}({len(s)} seeds)" for n, s in sorted(by.items(), key=lambda kv: sort_key(kv[0]))))
    md = ["# Results", ""]
    summary: dict = {}
    outdated = sorted({r.dir.name for r in runs if is_outdated(r.cfg)})
    if outdated:
        summary["outdated_runs"] = outdated
        msg = (f"{len(outdated)} runs were made with an older protocol and must be re-run before the numbers are "
               f"reported: {', '.join(outdated)}")
        print("[warn] " + msg)
        md += [f"> **Warning:** {msg}", ""]

    info = _safe("dataset summary", dataset_summary, isic_df, pad_df, out)
    if info:
        md += dataset_markdown(info)
    _safe("class distribution", fig_class_distribution, isic_df, pad_df, out / "fig_class_distribution.png")

    # ---- 1. domain gap ----------------------------------------------------------
    gap = domain_gap(by, args.n_boot) if "baseline" in by else {}
    in_ba = np.nan
    in_f1 = np.nan
    if gap:
        gdf, gcdf = gap_tables(gap)
        gdf.to_csv(out / "table_domain_gap.csv", index=False)
        gcdf.to_csv(out / "table_gap_per_class.csv", index=False)
        b = gap["baseline"]
        in_ba = mean_sd([m["balanced_acc"] for m in b["in_m"]])[0]
        in_f1 = mean_sd([m["macro_f1"] for m in b["in_m"]])[0]
        cr_ba = mean_sd([m["balanced_acc"] for m in b["cross_m"]])[0]
        cr_f1 = mean_sd([m["macro_f1"] for m in b["cross_m"]])[0]
        summary["domain_gap"] = {"baseline_in_domain_ba": in_ba, "baseline_cross_domain_ba": cr_ba,
                                 "baseline_in_domain_f1": in_f1, "baseline_cross_domain_f1": cr_f1}
        md += ["## 1. Domain gap of the source-only models", "",
               f"The baseline reaches a balanced accuracy of **{in_ba:.3f}** on the held-out ISIC 2019 test split "
               f"(n={b['n_in']}) but only **{cr_ba:.3f}** on PAD-UFES-20 smartphone images (n={b['n_cross']}): "
               f"a drop of {in_ba - cr_ba:.3f} ({100 * (in_ba - cr_ba) / in_ba:.1f}% of the in-domain value). "
               f"Macro-F1 falls from {in_f1:.3f} to {cr_f1:.3f}. 95% patient/lesion-level bootstrap CIs are in the table.", "",
               md_table(gdf.round(3)), "",
               "### Per-class recall", "", md_table(gcdf.round(3)), ""]
        for name, g in gap.items():
            _safe("domain gap fig", fig_domain_gap, g, name, out / f"fig_domain_gap_{name}.png")
        _safe("confusion", fig_confusions, [("Baseline, in-domain (ISIC test)", b["in_cm"]),
                                            ("Baseline, cross-domain (PAD-UFES-20)", b["cross_cm"])],
              out / "fig_confusion_baseline.png")

    # ---- 2. methods on PAD ------------------------------------------------------
    common_idx, folds = common_images(by, pad_df)
    res, y_c, _ = method_results(by, pad_df, common_idx, args.n_boot)
    mdf, pdf = method_tables(res, in_ba)
    mdf.to_csv(out / "table_methods.csv", index=False)
    pdf.to_csv(out / "table_per_class_recall.csv", index=False)
    pretty = mdf.copy()
    show = pd.DataFrame({"method": pretty["method"], "seeds": pretty["n_seeds"],
                         "balanced acc [95% CI]": [with_ci(r.ba, r.ba_lo, r.ba_hi) for r in pretty.itertuples()],
                         "macro-F1 [95% CI]": [with_ci(r.f1, r.f1_lo, r.f1_hi) for r in pretty.itertuples()]})
    if "d_ba" in pretty:
        show["ΔBA vs baseline [95% CI]"] = [with_ci(r.d_ba, r.d_ba_lo, r.d_ba_hi) if not np.isnan(r.d_ba) else "-" for r in pretty.itertuples()]
        show["ΔF1 vs baseline [95% CI]"] = [with_ci(r.d_f1, r.d_f1_lo, r.d_f1_hi) if not np.isnan(r.d_f1) else "-" for r in pretty.itertuples()]
        show["gap recovered (%)"] = pretty["gap_recovered_pct"]
    show["ISIC-test BA"] = pretty["isic_test_ba"]
    multi_seed = max(len(r["seeds"]) for r in res.values()) > 1
    if multi_seed:
        show["BA SD over seeds"] = pretty["ba_sd"]
        show["F1 SD over seeds"] = pretty["f1_sd"]
        per_seed_table(res).to_csv(out / "table_per_seed.csv", index=False)
    md += [f"## 2. Methods compared on the same PAD-UFES-20 images", "",
           f"{len(common_idx)} images from the held-out patients of fold(s) {folds}. Fine-tuned and DANN models are evaluated "
           "out-of-fold; the source-only models never saw PAD-UFES-20. 'Gap recovered' = (BA_method - BA_baseline) / "
           "(BA_baseline,in-domain - BA_baseline,PAD). 'ISIC-test BA' shows what a model keeps on the source domain.", "",
           md_table(show.round(3)), "", "### Per-class recall (PAD-UFES-20)", "",
           md_table(pdf.drop(columns=["run"]).round(3)), ""]
    summary["methods"] = mdf.to_dict(orient="records")

    pairs = pairwise_table(res, args.n_boot)
    if len(pairs):
        pairs.to_csv(out / "table_pairwise.csv", index=False)
        shown = pd.DataFrame({
            "A": [plots.method_label(a) for a in pairs.run_a], "B": [plots.method_label(b) for b in pairs.run_b],
            "ΔBA (A − B) [95% CI]": [with_ci(r.d_ba, r.d_ba_lo, r.d_ba_hi) for r in pairs.itertuples()],
            "ΔF1 (A − B) [95% CI]": [with_ci(r.d_f1, r.d_f1_lo, r.d_f1_hi) for r in pairs.itertuples()]})
        md += ["### Paired comparisons between methods", "",
               "Same patient resamples for A and B; the intervals are not adjusted for multiple comparisons.", "",
               md_table(shown), ""]

    methods = {n: r for n, r in res.items() if not is_sensitivity_run(n)}  # sensitivity runs are reported apart
    _safe("methods fig", fig_methods, methods, in_ba, in_f1, out / "fig_methods.png")
    _safe("per-class fig", fig_per_class, methods, out / "fig_per_class_recall.png")
    _safe("finetune fig", fig_finetune_curve, res, in_ba, out / "fig_finetune_curve.png")
    _safe("training curves", fig_training_curves, runs, out / "fig_training_curves.png")
    # best method within the project's scope: 'all' uses every labeled pool image, not a *small* target subset
    cand = [n for n in methods if n != "baseline" and not n.endswith("_kall")]
    if cand and gap:
        best = max(cand, key=lambda n: mean_sd([m["balanced_acc"] for m in res[n]["mets"]])[0])
        _safe("confusion best", fig_confusions,
              [("Baseline, cross-domain", sum(c.sum(0) for c in res["baseline"]["cms"])),
               (f"{plots.method_label(best)}, cross-domain", sum(c.sum(0) for c in res[best]["cms"]))],
              out / "fig_confusion_best_method.png")
        summary["best_method"] = best

    md += ["## Figures", ""] + [f"- `{p.name}`" for p in sorted(out.glob("fig_*.png"))]
    md += ["", "## Notes", "",
           "- The in-domain (ISIC test) and cross-domain (PAD-UFES-20) numbers are measured on different image sets with "
           "different class mixes, so the gap combines appearance shift, prior shift (see `fig_class_distribution.png`) "
           "and the different difficulty of the test sets.",
           "- PAD-UFES-20 has few melanomas; per-class recall of MEL has wide confidence intervals.",
           f"- Training seed(s): {sorted({r.seed for r in runs})}. The bootstrap intervals describe the uncertainty of "
           "the test images, not the variation between training runs.",
           "- `all` fine-tunes on every labeled image of the training pool. It is a reference point, not an upper bound: "
           "the pool is class-imbalanced and the low-learning-rate, 10-epoch schedule was not tuned for it.",
           "- No lesion masks are available, so Grad-CAM results (see `gradcam/`) are descriptive, not a localisation score.",
           "- The written analysis of these tables, including Grad-CAM and feature space, is `REPORT.md` (`writeup.py`)."]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"report written to {out}")


if __name__ == "__main__":
    main()
