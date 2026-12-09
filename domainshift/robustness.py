"""Robustness of the models to the image degradations that phone photos typically have.

Every degradation is built here from basic image-processing operations (convolution with explicit kernels, point
operations, resampling, the JPEG codec), at three severity levels, deterministic for a given seed. Both experiments use
the same functions:

1. Stability of the two app models (ONNX, CPU) on small example images cut from the published Grad-CAM figures:

       python -m domainshift.robustness stability --model_dir mobile/assets/model --examples result/gradcam \
           --out result/robustness

2. Held-out evaluation of trained checkpoints on PAD-UFES-20 under the same degradations. It needs the checkpoints and
   the PAD-UFES-20 images; ``scripts/build_robustness_notebook.py`` writes a Colab notebook that runs it:

       python -m domainshift.robustness evaluate --runs_dir runs --prep_dir prep --out robustness

The degradations need only NumPy and Pillow; PyTorch, ONNX Runtime and Matplotlib are imported where they are used.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .labels import CLASSES

SIZE = 256  # side of the image both models receive

# name: (label, what the level value means, the three levels from mild to severe)
DEGRADATIONS = {
    "noise": ("Sensor noise", "standard deviation (pixel range 0-1)", (0.04, 0.08, 0.16)),
    "defocus": ("Defocus blur", "Gaussian sigma in pixels", (1.0, 2.0, 4.0)),
    "motion": ("Motion blur", "blur length in pixels", (7, 13, 21)),
    "contrast": ("Low contrast", "contrast factor", (0.6, 0.4, 0.25)),
    "dark": ("Under-exposure", "brightness gain", (0.6, 0.4, 0.25)),
    "bright": ("Over-exposure", "brightness gain", (1.3, 1.6, 2.0)),
    "shadow": ("Uneven illumination", "amplitude of a brightness ramp", (0.3, 0.6, 0.9)),
    "cast": ("Warm colour cast", "red gain +x, blue gain -x", (0.1, 0.2, 0.3)),
    "lowres": ("Low resolution", "down-scaling factor", (0.5, 0.25, 0.125)),
    "jpeg": ("JPEG compression", "JPEG quality", (50, 20, 8)),
    "clutter": ("Cluttered background", "side of the picture inside the frame", (0.75, 0.55, 0.4)),
}


# ------------------------------------------------------------------------------------------- degradations
def gaussian_kernel(sigma: float) -> np.ndarray:
    """1-D Gaussian, cut off at 3 sigma and normalised to sum 1 (so flat areas keep their value)."""
    radius = max(1, int(math.ceil(3 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def filter_1d(x: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve one axis with a symmetric kernel; the border is handled by mirroring the image."""
    radius = len(kernel) // 2
    pad = [(0, 0)] * x.ndim
    pad[axis] = (radius, radius)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, pad, mode="reflect"), len(kernel), axis=axis)
    return windows @ kernel.astype(x.dtype)


def motion_kernel(length: float, angle: float) -> np.ndarray:
    """2-D line kernel: pixels within ``length`` along the direction ``angle``, with a narrow Gaussian cross-section."""
    radius = int(math.ceil(length / 2))
    v, u = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    along = u * math.cos(angle) + v * math.sin(angle)
    across = -u * math.sin(angle) + v * math.cos(angle)
    k = np.exp(-across ** 2 / (2 * 0.5 ** 2)) * (np.abs(along) <= length / 2)
    k = np.where(k > 1e-3, k, 0.0)  # drop negligible weights, then normalise, so that flat areas keep their value
    return k / k.sum()


def filter_2d(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate an (H,W,3) image with a small 2-D kernel (mirrored border); sums one shifted copy per weight."""
    radius = kernel.shape[0] // 2
    padded = np.pad(x, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    out = np.zeros_like(x)
    h, w = x.shape[:2]
    for dy, dx in zip(*np.nonzero(kernel)):
        out += kernel[dy, dx] * padded[dy:dy + h, dx:dx + w]
    return out


def _cluttered_background(side: int, rng: np.random.Generator) -> np.ndarray:
    """A synthetic busy background (cloth, objects, hair): muted random shapes and lines, slightly out of focus."""
    colour = lambda: tuple(int(128 + 0.6 * (v - 128)) for v in rng.integers(0, 256, 3))  # noqa: E731
    canvas = Image.new("RGB", (side, side), colour())
    draw = ImageDraw.Draw(canvas)
    for _ in range(60):
        x0, y0 = int(rng.integers(-side // 4, side)), int(rng.integers(-side // 4, side))
        w, h = int(rng.integers(side // 20, side // 3)), int(rng.integers(side // 20, side // 3))
        (draw.ellipse if rng.random() < 0.5 else draw.rectangle)([x0, y0, x0 + w, y0 + h], fill=colour())
    for _ in range(25):
        draw.line([int(v) for v in rng.integers(0, side, 4)], fill=colour(), width=int(rng.integers(1, 4)))
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    k = gaussian_kernel(1.5)
    return filter_1d(filter_1d(x, k, 0), k, 1)


def degrade(image: np.ndarray, name: str, level: int, seed: int = 0) -> np.ndarray:
    """Degraded copy of a uint8 (H,W,3) square image. ``level`` is 1 (mild) to 3 (severe)."""
    value = DEGRADATIONS[name][2][level - 1]
    # the random choices (noise pattern, blur direction, background) depend on the image, not on the level, so that the
    # three levels differ only in severity
    rng = np.random.default_rng([seed, list(DEGRADATIONS).index(name)])
    side = image.shape[0]
    if name == "jpeg":
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "JPEG", quality=int(value))
        return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8)
    if name == "lowres":
        small = max(1, round(side * value))
        low = Image.fromarray(image).resize((small, small), Image.BILINEAR)  # Pillow low-pass filters when shrinking
        return np.asarray(low.resize((side, side), Image.BICUBIC), dtype=np.uint8)

    x = image.astype(np.float32) / 255.0
    if name == "noise":
        x = x + value * rng.standard_normal(x.shape, dtype=np.float32)
    elif name == "defocus":
        k = gaussian_kernel(value)
        x = filter_1d(filter_1d(x, k, 0), k, 1)
    elif name == "motion":
        x = filter_2d(x, motion_kernel(value, rng.uniform(0, math.pi)).astype(np.float32))
    elif name == "contrast":
        x = x.mean() + value * (x - x.mean())
    elif name in ("dark", "bright"):
        x = x * value
    elif name == "shadow":
        yy, xx = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing="ij")
        phi = rng.uniform(0, 2 * math.pi)
        x = x * (1 + value * (math.cos(phi) * xx + math.sin(phi) * yy))[..., None].astype(np.float32)
    elif name == "cast":
        x = x * np.array([1 + value, 1.0, 1 - value], dtype=np.float32)
    elif name == "clutter":
        inner = max(1, round(side * value))
        picture = Image.fromarray(image).resize((inner, inner), Image.BICUBIC)
        x = _cluttered_background(side, rng).copy()
        top = (side - inner) // 2
        x[top:top + inner, top:top + inner] = np.asarray(picture, dtype=np.float32) / 255.0
    else:
        raise ValueError(f"unknown degradation {name}")
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def conditions() -> list[tuple[str, int]]:
    """("clean", 0) followed by every (degradation, level)."""
    return [("clean", 0)] + [(name, level) for name in DEGRADATIONS for level in (1, 2, 3)]


def apply(image: np.ndarray, condition: tuple[str, int], seed: int = 0) -> np.ndarray:
    return image if condition[0] == "clean" else degrade(image, condition[0], condition[1], seed)


# ------------------------------------------------------------------------------------------- 1. app models (ONNX)
# true classes of the rows of the two figures, as printed above each image
EXAMPLE_LABELS = {"isic": ["MEL", "NV", "AK", "MEL", "BCC", "BKL", "SCC", "AK", "NV", "BCC", "BKL", "SCC"],
                  "pad": ["NV", "AK", "SCC", "SCC", "NV", "BCC", "AK", "BKL", "BCC", "MEL", "BKL", "MEL"]}


def _runs(mask, shortest: int) -> list[tuple[int, int]]:
    """Start and end of every run of True values at least ``shortest`` long."""
    out, start = [], None
    for i, on in enumerate([*mask, False]):
        if on and start is None:
            start = i
        if not on and start is not None:
            if i - start >= shortest:
                out.append((start, i))
            start = None
    return out


def example_images(figure) -> list[np.ndarray]:
    """The pictures in the first column of a Grad-CAM example figure (no overlay), resized to the models' input size."""
    page = np.asarray(Image.open(figure).convert("RGB"), dtype=np.int16)
    ink = np.abs(page - 255).sum(2) > 6
    rows = _runs(ink[:, 20:150].mean(1) > 0.6, 100)
    left, right = _runs(ink[rows[1][0] + 5:rows[1][1] - 5].mean(0) > 0.6, 100)[0]
    crops = [page[top + 1:bottom - 1, left + 1:right - 1].astype(np.uint8) for top, bottom in rows]
    return [np.asarray(ImageOps.fit(Image.fromarray(c), (SIZE, SIZE), method=Image.BICUBIC), dtype=np.uint8)
            for c in crops]


def synthetic_negatives(side: int = SIZE) -> dict[str, np.ndarray]:
    """Pictures that are certainly not lesions: plain and textured skin colour, noise, a checkerboard."""
    rng = np.random.default_rng(7)
    skin = np.array([198, 150, 125], dtype=np.float32)
    flat = np.broadcast_to(skin, (side, side, 3))
    coarse = np.asarray(Image.fromarray(rng.integers(0, 256, (16, 16), np.uint8)).resize((side, side), Image.BICUBIC),
                        dtype=np.float32)
    textured = flat + (coarse[..., None] - 128) * 0.12 + rng.normal(0, 4, (side, side, 3))
    board = ((np.indices((side, side)).sum(0) // 32) % 2) * 255
    return {"flat skin colour": flat.astype(np.uint8).copy(),
            "textured skin colour": np.clip(textured, 0, 255).astype(np.uint8),
            "random noise": rng.integers(0, 256, (side, side, 3), np.uint8),
            "checkerboard": np.repeat(board[..., None], 3, 2).astype(np.uint8)}


class AppModels:
    """The gate and the classifier as the app runs them (ONNX Runtime), with the thresholds from the model cards."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        self.info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        self.gate_info = json.loads((model_dir / "gate_info.json").read_text(encoding="utf-8"))
        self.classes = [c["code"] for c in self.info["classes"]]
        providers = ["CPUExecutionProvider"]
        self.gate = ort.InferenceSession(str(model_dir / "gate.onnx"), providers=providers)
        self.classifier = ort.InferenceSession(str(model_dir / "skin_lesion.onnx"), providers=providers)

    def __call__(self, image: np.ndarray) -> dict:
        pixels = {"pixels": image[None]}
        gate = float(self.gate.run(["lesion_probability"], pixels)[0][0, 0])
        probs, cam, logits = self.classifier.run(["probabilities", "cam", "logits"], pixels)
        out = {"gate": gate, "accepted": gate >= self.gate_info["threshold"], "probs": probs[0], "cam": cam[0]}
        ood = self.info.get("ood")
        if ood:  # the energy score, the second way to reject photos (used by the app only without a gate)
            t = ood.get("temperature", 1.0)
            z = logits[0] / t
            out["energy"] = float(t * (z.max() + np.log(np.exp(z - z.max()).sum())))
            out["energy_accepted"] = out["energy"] >= ood["threshold"]
        return out


def stability(model_dir, examples_dir, out_dir) -> dict:
    """How much do the app's decisions change when the same picture is degraded?"""
    models = AppModels(model_dir)
    pictures = []
    for source in ("isic", "pad"):
        for i, img in enumerate(example_images(Path(examples_dir) / f"examples_{source}.png")):
            pictures.append({"source": source, "row": i, "label": EXAMPLE_LABELS[source][i], "image": img})
    negatives = synthetic_negatives()

    rows, clean = [], {}
    for condition in conditions():
        for n, p in enumerate(pictures):
            r = models(apply(p["image"], condition, seed=n))
            top = int(r["probs"].argmax())
            if condition[0] == "clean":
                clean[n] = (top, float(r["probs"][top]))
            rows.append({"kind": "lesion", "source": p["source"], "row": p["row"], "label": p["label"],
                         "degradation": condition[0], "level": condition[1], "gate": r["gate"],
                         "accepted": r["accepted"], "energy_accepted": r.get("energy_accepted"),
                         "prediction": models.classes[top], "unchanged": top == clean[n][0],
                         "clean_class_prob": float(r["probs"][clean[n][0]])})
        for n, (name, img) in enumerate(negatives.items()):
            r = models(apply(img, condition, seed=100 + n))
            rows.append({"kind": "negative", "source": name, "row": n, "label": "", "degradation": condition[0],
                         "level": condition[1], "gate": r["gate"], "accepted": r["accepted"],
                         "energy_accepted": r.get("energy_accepted"),
                         "prediction": models.classes[int(r["probs"].argmax())], "unchanged": None,
                         "clean_class_prob": None})

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "stability.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for condition in conditions():
        here = [r for r in rows if (r["degradation"], r["level"]) == condition]
        lesions = [r for r in here if r["kind"] == "lesion"]
        negative = [r for r in here if r["kind"] == "negative"]
        share = lambda items, key: float(np.mean([bool(r[key]) for r in items]))  # noqa: E731
        entry = {"degradation": condition[0], "level": condition[1],
                 "value": None if condition[0] == "clean" else DEGRADATIONS[condition[0]][2][condition[1] - 1],
                 "lesions_accepted_by_gate": share(lesions, "accepted"),
                 "negatives_accepted_by_gate": share(negative, "accepted"),
                 "prediction_unchanged": share(lesions, "unchanged"),
                 "prediction_unchanged_isic": share([r for r in lesions if r["source"] == "isic"], "unchanged"),
                 "prediction_unchanged_pad": share([r for r in lesions if r["source"] == "pad"], "unchanged"),
                 "correct_isic": int(sum(r["prediction"] == r["label"] for r in lesions if r["source"] == "isic"))}
        if lesions[0]["energy_accepted"] is not None:
            entry["lesions_accepted_by_energy"] = share(lesions, "energy_accepted")
            entry["negatives_accepted_by_energy"] = share(negative, "energy_accepted")
        summary.append(entry)
    result = {"n_lesions": len(pictures), "n_negatives": len(negatives),
              "n_per_source": {s: sum(p["source"] == s for p in pictures) for s in ("isic", "pad")},
              "images": "first column of result/gradcam/examples_{isic,pad}.png (154x154 re-renderings, resized to 256)",
              "caveat": "ISIC test images are held out for both models; the PAD-UFES-20 images were part of the app "
                        "model's training data, so for them only stability is meaningful",
              "classifier_sha256": models.info.get("onnx_sha256"), "gate_sha256": models.gate_info.get("onnx_sha256"),
              "gate_threshold": models.gate_info["threshold"],
              "energy_threshold": (models.info.get("ood") or {}).get("threshold"),
              "degradations": {k: {"label": v[0], "meaning": v[1], "levels": list(v[2])} for k, v in DEGRADATIONS.items()},
              "conditions": summary}
    (out_dir / "stability.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _plot_degradations(pictures, out_dir / "fig_degradations.png")
    _plot_stability(result, out_dir / "fig_stability.png")
    _plot_stages(models, pictures, out_dir / "fig_app_stages.png")
    return result


def _plot_degradations(pictures, path):
    from .plots import INK2, plt, savefig
    image = pictures[12]["image"]  # first PAD-UFES-20 example
    names = list(DEGRADATIONS)
    fig, axes = plt.subplots(len(names), 4, figsize=(6.4, 1.52 * len(names)))
    for i, name in enumerate(names):
        for level in range(4):
            ax = axes[i, level]
            ax.imshow(image if level == 0 else degrade(image, name, level, seed=12))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            title = "original" if level == 0 else f"{DEGRADATIONS[name][2][level - 1]:g}"
            ax.set_title(title, fontsize=8, color=INK2, loc="center", fontweight="normal", pad=2)
        axes[i, 0].set_ylabel(DEGRADATIONS[name][0], fontsize=8.5)
    fig.subplots_adjust(hspace=0.2, wspace=0.04)
    savefig(fig, path, dpi=150)


def _plot_stability(result, path):
    from .plots import heatmap, plt, savefig
    by = {(c["degradation"], c["level"]): c for c in result["conditions"]}
    names = list(DEGRADATIONS)
    labels = [DEGRADATIONS[n][0] for n in names]
    panels = [("prediction_unchanged", "Class unchanged (24 lesion images)"),
              ("lesions_accepted_by_gate", "Accepted by the gate (24 lesion images)")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.42 * len(names) + 1.2), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        mat = [[100 * by[(n, level)][key] for level in (1, 2, 3)] for n in names]
        heatmap(ax, mat, labels, ["mild", "medium", "severe"], vmin=0, vmax=100, fmt="{:.0f}%")
        ax.set_title(title, fontsize=10)
    savefig(fig, path)


def heat_overlay(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """The app's heatmap (mobile/lib/src/heatmap.dart): bilinear upsampling of the 7x7 map (pixel centres, as
    ``align_corners=False``), scaling by its maximum, then a yellow-to-red layer where the value exceeds 0.2."""
    side, (h, w) = image.shape[0], cam.shape
    sy = np.clip((np.arange(side) + 0.5) * h / side - 0.5, 0, h - 1)
    sx = np.clip((np.arange(side) + 0.5) * w / side - 0.5, 0, w - 1)
    y0, x0 = np.floor(sy).astype(int), np.floor(sx).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (sy - y0)[:, None], (sx - x0)[None, :]
    up = ((cam[np.ix_(y0, x0)] * (1 - fx) + cam[np.ix_(y0, x1)] * fx) * (1 - fy)
          + (cam[np.ix_(y1, x0)] * (1 - fx) + cam[np.ix_(y1, x1)] * fx) * fy)
    if up.max() > 0:
        up = up / up.max()
    strength = np.clip((up - 0.2) / 0.8, 0, 1)[..., None]
    colour = np.concatenate([np.full_like(strength, 255.0), 220 * (1 - strength), np.zeros_like(strength)], 2)
    alpha = 0.65 * strength
    return (image * (1 - alpha) + colour * alpha + 0.5).astype(np.uint8)


def _plot_stages(models: AppModels, pictures, path):
    """Input, network input, gate decision, activation map and result for four examples (one of them rejected)."""
    from .plots import INK, plt, savefig
    chosen = [pictures[i] for i in (1, 4, 12, 21)]
    rows = [(f"{'ISIC test' if p['source'] == 'isic' else 'PAD-UFES-20'}, true {p['label']}", p["image"]) for p in chosen]
    rows.append(("not a lesion", synthetic_negatives()["textured skin colour"]))
    headers = ["1. input, 256 px", "2. network, 224 px", "3. map, 7x7", "4. heatmap"]
    fig, axes = plt.subplots(len(rows), 4, figsize=(8.8, 2.35 * len(rows)))
    for i, (title, image) in enumerate(rows):
        r = models(image)
        top = int(r["probs"].argmax())
        cam = r["cam"][top]
        net = np.asarray(Image.fromarray(image).resize((224, 224), Image.BILINEAR))
        cells = [image, net, cam, heat_overlay(image, cam)] if r["accepted"] else [image, net, None, None]
        for j, cell in enumerate(cells):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if cell is None:
                text = "gate: not a lesion\n(not classified)" if j == 2 else ""
                ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, color=INK, transform=ax.transAxes)
            else:
                ax.imshow(cell, cmap="magma" if j == 2 else None, interpolation="nearest")
            if i == 0:
                ax.set_title(headers[j], fontsize=9)
        axes[i, 0].set_ylabel(title, fontsize=8.5)
        verdict = f"gate {r['gate']:.2f} -> " + (f"{models.classes[top]} {100 * r['probs'][top]:.0f}%"
                                                   if r["accepted"] else "rejected")
        axes[i, 3].set_xlabel(verdict, fontsize=9, color=INK)
    fig.subplots_adjust(hspace=0.22, wspace=0.08)
    savefig(fig, path, dpi=150)


# ------------------------------------------------------------------------------------------- 2. held-out PAD-UFES-20
RECIPES = ("baseline", "smartphone_aug", "ft_baseline_kall", "ft_smartphone_aug_kall")
ZERO_SHOT = ("baseline", "smartphone_aug")  # one model each, never trained on PAD-UFES-20


def build_pad_cache(pad_root, splits_csv, prep_dir) -> None:
    """The PAD-UFES-20 part of ``prepare.py`` for the images listed in ``splits_pad.csv`` (same folds, same resize)."""
    with open(splits_csv, encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    files = {p.stem: p for p in sorted(Path(pad_root).rglob("*.png"))}
    missing = [r["image_id"] for r in table if r["image_id"] not in files]
    if missing:
        raise SystemExit(f"{len(missing)} images of {splits_csv} are not under {pad_root} (e.g. {missing[0]})")
    prep_dir = Path(prep_dir)
    prep_dir.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(prep_dir / f"pad_{SIZE}.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(table), SIZE, SIZE, 3))
    for i, r in enumerate(table):
        img = ImageOps.exif_transpose(Image.open(files[r["image_id"]])).convert("RGB")
        arr[i] = np.asarray(ImageOps.fit(img, (SIZE, SIZE), method=Image.BICUBIC, centering=(0.5, 0.5)), np.uint8)
    arr.flush()
    with open(prep_dir / "pad_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "image_id", "label", "label_idx", "group", "fold"])
        for i, r in enumerate(table):
            writer.writerow([i, r["image_id"], r["label"], CLASSES.index(r["label"]), r["group"], r["fold"]])
    (prep_dir / "prep_meta.json").write_text(json.dumps({"files": {"pad": f"pad_{SIZE}.npy"}}))


def _degraded_job(args):
    image, condition, seed = args
    return apply(image, condition, seed)


def evaluate(runs_dir, prep_dir, out_dir, seed: int = 0, recipes=RECIPES, wanted=None, batch_size: int = 128,
             workers: int = 2) -> dict:
    """Balanced accuracy, macro-F1 and per-class recall of every recipe on PAD-UFES-20 under every condition.

    Fine-tuned recipes are scored out-of-fold (the model of fold k only on the patients of fold k), like the study.
    """
    import multiprocessing as mp

    import pandas as pd
    import torch

    from .augment import GPUAugment
    from .metrics import compute_metrics
    from .models import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir, prep_dir, out_dir = Path(runs_dir), Path(prep_dir), Path(out_dir)
    meta = json.loads((prep_dir / "prep_meta.json").read_text())
    df = pd.read_csv(prep_dir / "pad_manifest.csv")
    arr = np.load(prep_dir / meta["files"]["pad"], mmap_mode="r")
    images = np.stack([arr[i] for i in df["idx"]])
    y, folds = df["label_idx"].to_numpy(), df["fold"].to_numpy()

    pool = mp.Pool(workers) if workers > 1 else None  # started before the GPU is used; it only runs NumPy
    parts = {}  # recipe -> [(model, image size, mask of the images it is scored on, stored predictions)]
    for recipe in recipes:
        names = [(recipe, None)] if recipe in ZERO_SHOT else [(f"{recipe}_fold{k}", k) for k in sorted(set(folds))]
        parts[recipe] = []
        for name, k in names:
            run = runs_dir / f"seed{seed}" / name
            model, cfg = load_checkpoint(run / "model.pt", device)
            mask = np.ones(len(df), bool) if k is None else folds == k
            stored = run / ("preds_pad_all.npz" if k is None else f"preds_pad_fold{k}.npz")
            parts[recipe].append((model, cfg["img_size"], mask, stored))

    @torch.no_grad()
    def predict(model, img_size, batch) -> np.ndarray:
        prep = GPUAugment(img_size, "eval")  # as engine.predict
        out = []
        for s in range(0, len(batch), batch_size):
            x = prep(torch.from_numpy(batch[s:s + batch_size]).to(device))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
            out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out)

    results = {r: [] for r in recipes}
    sanity = {}
    todo = wanted or conditions()
    for n, condition in enumerate(todo):
        jobs = [(images[i], condition, i) for i in range(len(df))]
        degraded = np.stack(pool.map(_degraded_job, jobs, chunksize=32) if pool else [_degraded_job(j) for j in jobs])
        for recipe in recipes:
            probs = np.zeros((len(df), len(CLASSES)), np.float32)
            for model, img_size, mask, stored in parts[recipe]:
                probs[mask] = predict(model, img_size, degraded[mask])
                if condition[0] == "clean" and stored.exists():  # must reproduce the predictions of the training run
                    z = np.load(stored, allow_pickle=False)
                    old = dict(zip(z["ids"].tolist(), z["probs"]))
                    diff = [np.abs(p - old[i]).max() for i, p in zip(df["image_id"][mask], probs[mask]) if i in old]
                    s = sanity.setdefault(recipe, {"compared": 0, "max_abs_diff": 0.0})
                    s["compared"] += len(diff)
                    s["max_abs_diff"] = float(max([s["max_abs_diff"], *diff]))
            m = compute_metrics(y, probs.argmax(1))
            results[recipe].append({"degradation": condition[0], "level": condition[1],
                                    "balanced_acc": m["balanced_acc"], "macro_f1": m["macro_f1"],
                                    "accuracy": m["accuracy"], "recall": m["recall"]})
        line = ", ".join(f"{r} {results[r][-1]['balanced_acc']:.3f}" for r in recipes)
        print(f"[{n + 1}/{len(todo)}] {condition[0]} {condition[1]}: balanced accuracy {line}", flush=True)
    if pool:
        pool.close()
        pool.join()
    out = {"seed": seed, "n_images": int(len(df)), "classes": CLASSES, "recipes": results,
           "clean_vs_stored_predictions": sanity,
           "degradations": {k: {"label": v[0], "meaning": v[1], "levels": list(v[2])} for k, v in DEGRADATIONS.items()}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stability", help="app models (ONNX) on the example images")
    s.add_argument("--model_dir", default="mobile/assets/model")
    s.add_argument("--examples", default="result/gradcam")
    s.add_argument("--out", default="result/robustness")
    e = sub.add_parser("evaluate", help="checkpoints on held-out PAD-UFES-20")
    e.add_argument("--runs_dir", required=True)
    e.add_argument("--prep_dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    if args.command == "stability":
        r = stability(args.model_dir, args.examples, args.out)
        worst = min(r["conditions"][1:], key=lambda c: c["prediction_unchanged"])
        print(f"{len(r['conditions'])} conditions on {r['n_lesions']} lesion and {r['n_negatives']} other images; "
              f"least stable: {worst['degradation']} level {worst['level']} "
              f"({100 * worst['prediction_unchanged']:.0f}% unchanged); written to {args.out}")
    else:
        evaluate(args.runs_dir, args.prep_dir, args.out, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
