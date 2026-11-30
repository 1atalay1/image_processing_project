"""Metrics: accuracy, balanced accuracy, macro-F1, per-class recall/precision/F1, confusion matrices,
and patient/lesion-level (cluster) bootstrap confidence intervals.

Everything is computed from confusion matrices, which makes the cluster bootstrap cheap: per-group
confusion matrices are summed for each resample instead of recomputing predictions.

Convention: balanced accuracy and macro-F1 average over the classes that have at least one true sample
(for the complete datasets that is all six classes, so this equals the scikit-learn definitions).
"""
from __future__ import annotations

import warnings

import numpy as np

from .labels import CLASSES

K = len(CLASSES)


def confusion(y_true, y_pred, k: int = K) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    support = cm.sum(1)
    predicted = cm.sum(0)
    diag = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, diag / support, np.nan)
        precision = np.where(predicted > 0, diag / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    present = support > 0
    f1 = np.where(present, f1, np.nan)
    return {
        "accuracy": float(diag.sum() / cm.sum()) if cm.sum() else float("nan"),
        "balanced_acc": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
    }


def compute_metrics(y_true, y_pred, probs=None) -> dict:
    cm = confusion(y_true, y_pred)
    m = metrics_from_cm(cm)
    m["confusion"] = cm.tolist()
    m["n"] = int(len(y_true))
    if probs is not None:
        m["auroc_macro"] = macro_auroc(y_true, probs)
    return m


def macro_auroc(y_true, probs) -> float:
    """One-vs-rest macro AUROC over classes that have both positives and negatives."""
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    aucs = []
    for c in range(probs.shape[1]):
        pos = y_true == c
        if pos.any() and (~pos).any():
            aucs.append(roc_auc_score(pos, probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


# --------------------------------------------------------------------------------------
# Cluster bootstrap
# --------------------------------------------------------------------------------------
def group_confusions(y_true, y_pred, groups, group_index: dict, k: int = K) -> np.ndarray:
    """Per-group confusion matrices, shape (G,K,K). ``group_index`` maps group id -> row (shared across methods)."""
    g = np.array([group_index[x] for x in groups], dtype=int)
    out = np.zeros((len(group_index), k, k), dtype=np.int64)
    np.add.at(out, (g, np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return out


def make_group_index(groups) -> dict:
    return {g: i for i, g in enumerate(sorted(set(groups)))}


_KEYS = ("accuracy", "balanced_acc", "macro_f1")


def bootstrap_samples(cms_per_run: list[np.ndarray], n_boot: int = 1000, seed: int = 0,
                      baseline_cms: list[np.ndarray] | None = None) -> dict:
    """Raw cluster-bootstrap samples of the mean (over runs, e.g. seeds) of each metric.

    cms_per_run : list of (G,K,K) group-level confusion matrices; every entry must use the same group index.
    baseline_cms: if given, each sample is the *paired difference* (method - baseline) on identical resamples.
    Returns {'accuracy'|'balanced_acc'|'macro_f1': (n_boot,), 'recall': (n_boot,K)}.
    """
    rng = np.random.default_rng(seed)
    G = cms_per_run[0].shape[0]
    stats = {k: np.empty(n_boot) for k in _KEYS}
    recalls = np.empty((n_boot, cms_per_run[0].shape[-1]))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # classes absent from a resample -> nan recall
        for b in range(n_boot):
            sel = rng.integers(0, G, G)
            ms = [metrics_from_cm(c[sel].sum(0)) for c in cms_per_run]
            bs = [metrics_from_cm(c[sel].sum(0)) for c in baseline_cms] if baseline_cms is not None else None
            for key in _KEYS:
                v = np.mean([m[key] for m in ms])
                if bs is not None:
                    v -= np.mean([m[key] for m in bs])
                stats[key][b] = v
            rec = np.nanmean([m["recall"] for m in ms], axis=0)
            if bs is not None:
                rec = rec - np.nanmean([m["recall"] for m in bs], axis=0)
            recalls[b] = rec
    return {**stats, "recall": recalls}


def ci95(samples: dict) -> dict:
    """95% percentile intervals from ``bootstrap_samples``: {metric: (lo, hi)}; 'recall' -> (lo list, hi list)."""
    out = {k: (float(np.nanpercentile(samples[k], 2.5)), float(np.nanpercentile(samples[k], 97.5))) for k in _KEYS}
    out["recall"] = (np.nanpercentile(samples["recall"], 2.5, axis=0).tolist(),
                     np.nanpercentile(samples["recall"], 97.5, axis=0).tolist())
    return out


def bootstrap(cms_per_run: list[np.ndarray], n_boot: int = 1000, seed: int = 0,
              baseline_cms: list[np.ndarray] | None = None) -> dict:
    """95% cluster-bootstrap CI (see ``bootstrap_samples``)."""
    return ci95(bootstrap_samples(cms_per_run, n_boot, seed, baseline_cms))
