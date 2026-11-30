"""Standalone evaluation of one or more checkpoints on a named subset of ISIC 2019 or PAD-UFES-20.

Examples
--------
    # in-domain: held-out ISIC test split (lesion-level split)
    python -m domainshift.evaluate --ckpt runs/seed0/baseline/model.pt --prep_dir prep --domain isic --split test
    # cross-domain, zero-shot: every PAD-UFES-20 smartphone image
    python -m domainshift.evaluate --ckpt runs/seed0/baseline/model.pt --prep_dir prep --domain pad --split all
    # one patient-level PAD-UFES-20 fold
    python -m domainshift.evaluate --ckpt runs/seed0/dann_fold2/model.pt --prep_dir prep --domain pad --split fold2

Reports accuracy, balanced accuracy, macro-F1, macro AUROC, per-class recall/precision/F1 and the confusion matrix,
with 95% patient/lesion-level (cluster) bootstrap confidence intervals. Writes ``eval_<domain>_<split>.json``,
``preds_<domain>_<split>.npz`` and a confusion-matrix PNG into ``eval/`` next to the checkpoint (or into --out_dir).
It never overwrites the prediction files of the training run itself, which ``report.py`` reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_domain, select_split
from .engine import get_device, predict
from .labels import CLASSES
from .metrics import bootstrap, compute_metrics, group_confusions, make_group_index
from .models import load_checkpoint


def evaluate_checkpoint(ckpt, prep_dir, domain: str, split_spec: str, out_dir=None, n_boot: int = 1000,
                        plots: bool = True, device=None, verbose: bool = True) -> dict:
    device = device or get_device()
    model, cfg = load_checkpoint(ckpt, device)
    dom = load_domain(prep_dir, domain)
    split = select_split(dom, split_spec)
    probs = predict(model, split, device, cfg["img_size"])
    pred = probs.argmax(1)
    m = compute_metrics(split.y, pred, probs)
    gi = make_group_index(split.groups)
    ci = bootstrap([group_confusions(split.y, pred, split.groups, gi)], n_boot=n_boot)
    m["ci95"] = {k: list(v) if k != "recall" else [list(v[0]), list(v[1])] for k, v in ci.items()}
    m["n_groups"] = len(gi)

    out_dir = Path(out_dir) if out_dir else Path(ckpt).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{domain}_{split_spec}"
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(m, indent=2))
    np.savez_compressed(out_dir / f"preds_{tag}.npz", probs=probs.astype(np.float32), y=split.y, idx=split.idx,
                        ids=np.asarray(split.ids, dtype=str), groups=np.asarray(split.groups, dtype=str))
    if plots:
        from .plots import confusion_png
        confusion_png(m["confusion"], CLASSES, out_dir / f"cm_{tag}.png", title=f"{Path(ckpt).parent.name} - {tag}")
    if verbose:
        print(summarize(f"{Path(ckpt).parent.name} | {tag}", m))
    return m


def summarize(title: str, m: dict) -> str:
    ci = m.get("ci95", {})

    def f(key, label):
        s = f"{label} {m[key]:.3f}"
        if key in ci:
            s += f" [{ci[key][0]:.3f}, {ci[key][1]:.3f}]"
        return s

    lines = [f"{title}  (n={m['n']})",
             "  " + " | ".join([f("balanced_acc", "balanced acc"), f("macro_f1", "macro-F1"), f("accuracy", "acc")]
                              + ([f"AUROC {m['auroc_macro']:.3f}"] if "auroc_macro" in m else []))]
    head = "  class      " + " ".join(f"{c:>6}" for c in CLASSES)
    rec = "  recall     " + " ".join("   n/a" if np.isnan(r) else f"{r:6.3f}" for r in m["recall"])
    sup = "  support    " + " ".join(f"{s:6d}" for s in m["support"])
    return "\n".join(lines + [head, rec, sup])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--domain", required=True, choices=["isic", "pad"])
    ap.add_argument("--split", required=True, help="isic: train|val|test|all   pad: all|fold<K>|pool<K>")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args(argv)
    for ck in args.ckpt:
        evaluate_checkpoint(ck, args.prep_dir, args.domain, args.split, args.out_dir, args.n_boot, not args.no_plots)


if __name__ == "__main__":
    main()
