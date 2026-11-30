"""Grad-CAM analysis: where does each model look on dermoscopic vs. smartphone images?

    python -m domainshift.gradcam --runs_dir runs --prep_dir prep --seed 0

Models compared (whatever exists in the run directory): baseline, smartphone_aug, fine-tuned from the baseline
(k = --ft_size), the best fine-tuned method of ``report/table_methods.csv`` ('all' excluded) and DANN.

Images
    PAD-UFES-20  every fold, analysed by models whose training pool did not contain that fold (out-of-fold; the
                 source-only models never saw PAD-UFES-20). --folds restricts this.
    ISIC test    --n_stats random images, analysed with the fold-wise models of the first fold.
The explained class is the model's own prediction. Grad-CAM is taken on the last convolutional feature map.

Outputs in ``<runs_dir>/gradcam``
    examples_isic.png, examples_pad.png   image + one overlay per model (blue = high class evidence, white contour = 60% level)
    cam_stats.csv                         per image x model statistics
    cam_summary.csv                       their means per domain x model
    cam_summary_by_correct.csv            the same, separately for correct and wrong predictions
    cam_meta.json                         models, folds and image counts used
    fig_cam_stats.png                     summary of the statistics

Statistics (no lesion masks exist for either dataset, so these are descriptive proxies, not a localisation score)
    center_ratio  CAM mass inside the central disc (radius 0.5 of the half image) / area share of that disc.
                  1 = uniform, >1 = centre-focused (the lesion is usually centred in both datasets)
    border_ratio  CAM mass in the outer ring (radius > 0.9) / area share. >1 = attention on the periphery, where
                  dermoscopic vignettes, rulers and smartphone backgrounds live
    entropy       normalised Shannon entropy of the CAM (0 = one hot spot, 1 = spread over the whole image)
    com_offset    distance of the CAM centre of mass from the image centre (0..1.41)
    iou_vs_base   IoU of the top-20% CAM region with the baseline model's top-20% region on the same image
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import plots
from .augment import GPUAugment
from .data import Split, load_domain, make_loader, select_split
from .engine import get_device
from .labels import CLASSES
from .models import load_checkpoint
from .plots import INK, plt

SOURCE_MODELS = ("baseline", "smartphone_aug")  # one run per seed; every other method has one run per PAD fold
STAT_COLUMNS = ["center_ratio", "border_ratio", "entropy", "com_offset", "iou_vs_base"]


def grad_cam(model, x: torch.Tensor, target: torch.Tensor | None = None):
    """Grad-CAM for a batch. Returns (cam (B,H,W) in [0,1], logits, explained class)."""
    model.eval()
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        fmap = model.feature_map(x)
        logits = model.head(fmap)
        cls = logits.argmax(1) if target is None else target
        score = logits.gather(1, cls[:, None]).sum()
        grads, = torch.autograd.grad(score, fmap)
    w = grads.mean((2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.amax((1, 2), keepdim=True).clamp(min=1e-8)
    return cam, logits.detach(), cls.detach()


def cam_stats(cam: torch.Tensor) -> dict:
    B, H, W = cam.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=cam.device), torch.linspace(-1, 1, W, device=cam.device), indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2)
    p = cam / cam.sum((1, 2), keepdim=True).clamp(min=1e-8)
    center, border = r < 0.5, r > 0.9
    ent = -(p * (p + 1e-12).log()).sum((1, 2)) / math.log(H * W)
    cx, cy = (p * xx).sum((1, 2)), (p * yy).sum((1, 2))
    return {"center_ratio": (p * center).sum((1, 2)) / center.float().mean(),
            "border_ratio": (p * border).sum((1, 2)) / border.float().mean(),
            "entropy": ent, "com_offset": torch.sqrt(cx ** 2 + cy ** 2)}


def top_region(cam: torch.Tensor, frac: float = 0.2) -> torch.Tensor:
    flat = cam.flatten(1)
    k = max(1, int(flat.shape[1] * (1 - frac)))
    thr = flat.kthvalue(k, dim=1).values
    return cam >= thr[:, None, None]


def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a & b).sum((1, 2)).float() / (a | b).sum((1, 2)).clamp(min=1).float()


# --------------------------------------------------------------------------------------
# Which models
# --------------------------------------------------------------------------------------
def best_finetune_run(runs_dir) -> str | None:
    """Fine-tuned method with the best PAD balanced accuracy in the report ('all' is not a small-subset method)."""
    table = Path(runs_dir) / "report" / "table_methods.csv"
    if not table.exists():
        return None
    t = pd.read_csv(table)
    t = t[t["run"].str.startswith("ft_") & ~t["run"].str.endswith("_kall")]
    return None if t.empty else str(t.loc[t["ba"].idxmax(), "run"])


def model_names(runs_dir, ft_size: str = "20") -> list[str]:
    names = ["baseline", "smartphone_aug", f"ft_baseline_k{ft_size}", best_finetune_run(runs_dir) or "ft_smartphone_aug_k50",
             "dann", "dann_smartphone_aug"]
    return list(dict.fromkeys(names))


def find_models(runs_dir, seed: int, fold: int, names: list[str]) -> dict:
    s = Path(runs_dir) / f"seed{seed}"
    paths = {nm: (s / nm if nm in SOURCE_MODELS else s / f"{nm}_fold{fold}") / "model.pt" for nm in names}
    return {nm: p for nm, p in paths.items() if p.exists()}


def available_folds(runs_dir, seed: int, names: list[str]) -> list[int]:
    """Folds for which every fold-wise model (among those that exist at all) has a checkpoint."""
    s = Path(runs_dir) / f"seed{seed}"
    sets = []
    for nm in names:
        if nm in SOURCE_MODELS:
            continue
        found = {int(m.group(1)) for d in s.glob(f"{nm}_fold*") if (d / "model.pt").exists()
                 and (m := re.fullmatch(rf"{re.escape(nm)}_fold(\d+)", d.name))}
        if found:
            sets.append(found)
    return sorted(set.intersection(*sets)) if sets else []


class ModelStore:
    """Loads checkpoints once; keeps the source-only models, drops the fold-wise ones after their fold."""

    def __init__(self, device):
        self.device, self.cache, self.img_size = device, {}, None

    def get(self, paths: dict) -> dict:
        keep = {str(p) for p in paths.values()}
        self.cache = {k: v for k, v in self.cache.items() if k in keep or Path(k).parent.name in SOURCE_MODELS}
        out = {}
        for nm, p in paths.items():
            if str(p) not in self.cache:
                self.cache[str(p)], cfg = load_checkpoint(p, self.device)
                self.img_size = cfg["img_size"]
            out[nm] = self.cache[str(p)]
        return out


def subset(split: Split, n: int, seed: int) -> Split:
    if len(split) <= n:
        return split
    sel = np.sort(np.random.default_rng(seed).permutation(len(split))[:n])
    return Split(split.arr_path, split.idx[sel], split.y[sel], split.groups[sel], split.ids[sel])


# --------------------------------------------------------------------------------------
# Analysis and figures
# --------------------------------------------------------------------------------------
def overlay(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """img (H,W,3) float [0,1]; blue alpha-blend proportional to CAM."""
    rgb = plots.SEQ_CMAP(0.35 + 0.65 * cam)[..., :3]
    a = (0.8 * np.clip((cam - 0.25) / 0.75, 0, 1) ** 0.8)[..., None]  # low evidence stays transparent
    return img * (1 - a) + rgb * a


def analyse_domain(domain: str, split: Split, models: dict, device, img_size: int, n_per_class: int, seed: int,
                   batch_size: int = 32):
    prep = GPUAugment(img_size, "eval")
    rng = np.random.default_rng(seed + 7)
    ex_pos = []
    for c in range(len(CLASSES)):
        pos = np.where(split.y == c)[0]
        ex_pos += list(rng.permutation(pos)[:n_per_class])
    ex_pos = sorted(int(i) for i in ex_pos)
    ex = {"img": {}, "cam": {m: {} for m in models}, "pred": {m: {} for m in models}}
    rows = []
    offset = 0
    names = list(models)
    for xb, yb in make_loader(split, batch_size, shuffle=False):
        x = prep(xb.to(device))
        B = x.shape[0]
        tops, cams, stats, preds = {}, {}, {}, {}
        for nm, model in models.items():
            cam, _, cls = grad_cam(model, x)
            cams[nm], preds[nm], stats[nm] = cam, cls, cam_stats(cam)
            tops[nm] = top_region(cam)
        for b in range(B):
            g = offset + b
            if g in ex_pos:
                ex["img"][g] = x[b].permute(1, 2, 0).cpu().numpy()
                for nm in names:
                    ex["cam"][nm][g] = cams[nm][b].cpu().numpy()
                    ex["pred"][nm][g] = int(preds[nm][b])
        for nm in names:
            agree = iou(tops[nm], tops["baseline"]) if "baseline" in tops else torch.full((B,), float("nan"))
            for b in range(B):
                rows.append({"domain": domain, "model": nm, "image_id": split.ids[offset + b], "label": int(yb[b]),
                             "pred": int(preds[nm][b]), "correct": int(preds[nm][b]) == int(yb[b]),
                             **{k: float(v[b]) for k, v in stats[nm].items()}, "iou_vs_base": float(agree[b])})
        offset += B
    return pd.DataFrame(rows), ex, ex_pos


def fig_examples(ex, ex_pos, split, models, title, path):
    names = list(models)
    ncol = 1 + len(names)
    fig, axes = plt.subplots(len(ex_pos), ncol, figsize=(2.15 * ncol, 2.25 * len(ex_pos)), squeeze=False)
    for r, g in enumerate(ex_pos):
        img = ex["img"][g]
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"true: {CLASSES[int(split.y[g])]}", fontsize=8.5, color=INK, loc="left")
        for c, nm in enumerate(names, start=1):
            cam = ex["cam"][nm][g]
            axes[r, c].imshow(overlay(img, cam))
            axes[r, c].contour(cam, levels=[0.6], colors=["white"], linewidths=1.0)
            ok = ex["pred"][nm][g] == int(split.y[g])
            axes[r, c].set_title(f"{CLASSES[ex['pred'][nm][g]]} ({'ok' if ok else 'wrong'})", fontsize=8.5, color=INK, loc="left")
    for ax in axes.ravel():
        ax.axis("off")
    for c, nm in enumerate(names, start=1):
        axes[0, c].annotate(plots.method_label(nm), (0.5, 1.28), xycoords="axes fraction", ha="center", fontsize=9,
                            fontweight="bold", color=INK)
    axes[0, 0].annotate("image", (0.5, 1.28), xycoords="axes fraction", ha="center", fontsize=9, fontweight="bold", color=INK)
    fig.suptitle(title, y=0.995, fontsize=11, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.93, wspace=0.05, hspace=0.35)
    plots.savefig(fig, path, dpi=110)


def fig_stats(summary: pd.DataFrame, path):
    panels = [("center_ratio", "Centre focus (CAM mass / area, 1 = uniform)"),
              ("border_ratio", "Peripheral attention (outer ring, 1 = uniform)"),
              ("entropy", "CAM entropy (0 = focused, 1 = diffuse)"),
              ("iou_vs_base", "Overlap of top-20% region with baseline CAM")]
    models = list(dict.fromkeys(summary["model"]))
    domains = [("isic", "ISIC test (dermoscopy)"), ("pad", "PAD-UFES-20 (smartphone)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6))
    w = 0.82 / len(models)
    for ax, (col, title) in zip(axes.ravel(), panels):
        top = 0.0
        for i, nm in enumerate(models):
            vals = []
            for d, _ in domains:
                s = summary[(summary["model"] == nm) & (summary["domain"] == d)]
                vals.append(float(s[col].iloc[0]) if len(s) else np.nan)
            xs = np.arange(len(domains)) + (i - (len(models) - 1) / 2) * w
            ax.bar(xs, vals, w - 0.015, color=plots.method_color(nm), label=plots.method_label(nm), zorder=3)
            for x_, v in zip(xs, vals):
                if not np.isnan(v):
                    ax.text(x_, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
                    top = max(top, v)
        ax.set_ylim(0, top * 1.12 if top else 1)
        ax.set_xticks(np.arange(len(domains)), [lab for _, lab in domains])
        ax.set_title(title, fontsize=10)
        plots.style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=min(len(models), 6), fontsize=8.5)  # never over the bars
    plots.savefig(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="PAD folds (default: all with checkpoints)")
    ap.add_argument("--ft_size", default="20", help="fine-tune-from-baseline run to include")
    ap.add_argument("--n_stats", type=int, default=600, help="ISIC test images for the statistics")
    ap.add_argument("--n_per_class", type=int, default=2, help="example images per class and domain")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    out = Path(args.out_dir) if args.out_dir else runs_dir / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    names = model_names(runs_dir, args.ft_size)
    isic, pad = load_domain(args.prep_dir, "isic"), load_domain(args.prep_dir, "pad")
    folds = args.folds or available_folds(runs_dir, args.seed, names) or sorted(pad.df["fold"].unique().tolist())
    first = find_models(runs_dir, args.seed, folds[0], names)
    if "baseline" not in first:
        raise SystemExit("baseline model not found; run the baseline stage first")
    print("models:", ", ".join(first), "| PAD folds:", folds)
    store = ModelStore(device)

    frames = []
    models = store.get(first)
    isic_split = subset(select_split(isic, "test"), args.n_stats, args.seed)
    df, ex, ex_pos = analyse_domain("isic", isic_split, models, device, store.img_size, args.n_per_class, args.seed)
    frames.append(df.assign(fold=folds[0]))
    fig_examples(ex, ex_pos, isic_split, models, "ISIC 2019 test (dermoscopy)", out / "examples_isic.png")
    print(f"isic: {len(isic_split)} images analysed")

    n_pad = 0
    for i, fold in enumerate(folds):
        paths = find_models(runs_dir, args.seed, fold, names)
        if set(paths) != set(first):
            raise SystemExit(f"fold {fold} has a different set of models ({sorted(paths)}) than fold {folds[0]}")
        models = store.get(paths)
        split = select_split(pad, f"fold{fold}")
        df, ex, ex_pos = analyse_domain("pad", split, models, device, store.img_size,
                                        args.n_per_class if i == 0 else 0, args.seed)
        frames.append(df.assign(fold=fold))
        if i == 0:
            fig_examples(ex, ex_pos, split, models, f"PAD-UFES-20 fold {fold} (smartphone)", out / "examples_pad.png")
        n_pad += len(split)
        print(f"pad fold {fold}: {len(split)} images analysed")

    stats = pd.concat(frames, ignore_index=True)
    stats.to_csv(out / "cam_stats.csv", index=False)
    agg = {c: (c, "mean") for c in STAT_COLUMNS}
    summ = stats.groupby(["domain", "model"], sort=False).agg(**agg, accuracy=("correct", "mean"),
                                                              n=("correct", "size")).reset_index()
    summ.to_csv(out / "cam_summary.csv", index=False)
    by_correct = stats.groupby(["domain", "model", "correct"], sort=False).agg(**agg, n=("correct", "size")).reset_index()
    by_correct.to_csv(out / "cam_summary_by_correct.csv", index=False)
    (out / "cam_meta.json").write_text(json.dumps(
        {"models": list(first), "seed": args.seed, "pad_folds": folds, "n_pad": n_pad, "n_isic": len(isic_split),
         "isic_fold_models": folds[0]}, indent=2))
    fig_stats(summ, out / "fig_cam_stats.png")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summ.round(3).to_string(index=False))
    print(f"Grad-CAM outputs written to {out}")


if __name__ == "__main__":
    main()
