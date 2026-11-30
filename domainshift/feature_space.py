"""Feature-space view of the domain shift: are dermoscopic and smartphone images separable in the feature space?

    python -m domainshift.feature_space --runs_dir runs --prep_dir prep --seed 0

For every available model (the same set as in ``gradcam.py``) the pooled backbone features of ISIC-test and held-out
PAD-UFES-20 images are compared. The *proxy A-distance* (2 * (1 - 2 * error) of a logistic-regression domain classifier
on the features, in [0, 2]) puts a number on it: ~2 = domains perfectly separable, ~0 = indistinguishable. A successful
alignment (e.g. DANN) should lower it. The classifier is cross-validated with folds grouped by lesion / patient. The
distance is computed per PAD fold (fold-wise models analyse the fold they did not train on) and averaged; the t-SNE
plot shows the first fold.

Outputs in ``<runs_dir>/features``: fig_tsne_domains.png, feature_distance.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .data import load_domain, select_split
from .engine import get_device, predict
from .gradcam import ModelStore, available_folds, find_models, model_names, subset
from .plots import plt


def proxy_a_distance(f_a: np.ndarray, f_b: np.ndarray, seed: int = 0, groups_a=None, groups_b=None) -> tuple[float, float]:
    """(accuracy, proxy A-distance) of a linear domain classifier on balanced samples of both feature sets."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n = min(len(f_a), len(f_b))
    rng = np.random.default_rng(seed)
    ia, ib = rng.permutation(len(f_a))[:n], rng.permutation(len(f_b))[:n]
    X = np.concatenate([f_a[ia], f_b[ib]])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if groups_a is None or groups_b is None:
        acc = cross_val_score(clf, X, y, cv=StratifiedKFold(5)).mean()
    else:  # a patient / lesion is never in both the fitting and the scoring part
        groups = np.r_[np.char.add("a:", np.asarray(groups_a, dtype=str)[ia]),
                       np.char.add("b:", np.asarray(groups_b, dtype=str)[ib])]
        acc = cross_val_score(clf, X, y, cv=StratifiedGroupKFold(5), groups=groups).mean()
    return float(acc), float(2 * (1 - 2 * (1 - acc)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="PAD folds (default: all with checkpoints)")
    ap.add_argument("--ft_size", default="20")
    ap.add_argument("--n_points", type=int, default=500, help="images per domain")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args(argv)

    from sklearn.manifold import TSNE
    runs_dir = Path(args.runs_dir)
    out = Path(args.out_dir) if args.out_dir else runs_dir / "features"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    names = model_names(runs_dir, args.ft_size)
    isic, pad = load_domain(args.prep_dir, "isic"), load_domain(args.prep_dir, "pad")
    folds = args.folds or available_folds(runs_dir, args.seed, names) or sorted(pad.df["fold"].unique().tolist())
    first = find_models(runs_dir, args.seed, folds[0], names)
    if not first:
        raise SystemExit("no models found")
    s_isic = subset(select_split(isic, "test"), args.n_points, args.seed)
    store = ModelStore(device)

    fig, axes = plt.subplots(1, len(first), figsize=(3.9 * len(first), 4.0), squeeze=False)
    values: dict = {nm: [] for nm in first}
    isic_features: dict = {}  # source-only models give the same ISIC features for every fold
    for i, fold in enumerate(folds):
        paths = find_models(runs_dir, args.seed, fold, names)
        if set(paths) != set(first):
            raise SystemExit(f"fold {fold} has a different set of models ({sorted(paths)}) than fold {folds[0]}")
        s_pad = subset(select_split(pad, f"fold{fold}"), args.n_points, args.seed)
        for j, (nm, model) in enumerate(store.get(paths).items()):
            key = str(paths[nm])
            if key not in isic_features:
                isic_features[key] = predict(model, s_isic, device, store.img_size, return_features=True)[1]
            f_i = isic_features[key]
            f_p = predict(model, s_pad, device, store.img_size, return_features=True)[1]
            acc, dist = proxy_a_distance(f_i, f_p, args.seed, s_isic.groups, s_pad.groups)
            values[nm].append((acc, dist, len(f_i), len(f_p)))
            if i == 0:
                ax = axes[0, j]
                z = TSNE(n_components=2, init="pca", perplexity=min(30, (len(f_i) + len(f_p)) // 4), random_state=args.seed)
                emb = z.fit_transform(np.concatenate([f_i, f_p]))
                ax.scatter(emb[:len(f_i), 0], emb[:len(f_i), 1], s=9, color=plots.DOMAIN_COLORS["in"], alpha=0.7, lw=0,
                           label="ISIC test")
                ax.scatter(emb[len(f_i):, 0], emb[len(f_i):, 1], s=9, color=plots.DOMAIN_COLORS["cross"], alpha=0.7, lw=0,
                           label=f"PAD-UFES-20 (fold {fold})")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
    rows = []
    for j, nm in enumerate(first):
        v = np.array(values[nm])
        acc, dist = v[:, 0].mean(), v[:, 1].mean()
        rows.append({"model": nm, "domain_classifier_acc": acc, "proxy_a_distance": dist,
                     "proxy_a_distance_sd": v[:, 1].std(ddof=1) if len(v) > 1 else np.nan, "n_folds": len(v),
                     "n_isic": int(v[0, 2]), "n_pad_per_fold": float(v[:, 3].mean())})
        axes[0, j].set_title(f"{plots.method_label(nm)}\ndomain acc {acc:.2f} | proxy A-distance {dist:.2f}", fontsize=9.5)
    axes[0, 0].legend(loc="lower left", fontsize=8, markerscale=2)
    plots.savefig(fig, out / "fig_tsne_domains.png")
    pd.DataFrame(rows).to_csv(out / "feature_distance.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"feature-space outputs written to {out}")


if __name__ == "__main__":
    main()
