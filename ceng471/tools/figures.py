"""Image-processing figures for the course report, computed with the project's own code.

    python ceng471/tools/figures.py [resampling] [kernel] [augmentation] [degradations] [stages]

Without a name all figures are drawn. The last two re-arrange two figures of the study (they need ONNX Runtime for
``stages``) so that they fit the width of the page.

* fig_resampling.png / resampling.json: why the app repeats Pillow's anti-aliased bicubic resize. A zone plate (a test
  pattern whose frequency grows with the distance from the centre) is shrunk by four methods; wherever the pattern is
  finer than the new pixel grid can show, the correct result is flat grey, and any remaining structure is aliasing.
* fig_augmentation_stages.png: the steps of the smartphone augmentation (domainshift/augment.py) on two dermoscopy
  images with a dark surround.
* fig_degradations_wide.png, fig_app_stages_wide.png: the degradation examples and the app stages of the robustness
  study (domainshift/robustness.py) in a layout that is as wide as the page; the original figures stay in
  result/robustness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from domainshift.augment import GPUAugment  # noqa: E402
from domainshift.plots import INK2, plt, savefig  # noqa: E402
from domainshift.robustness import example_images  # noqa: E402

OUT = ROOT / "ceng471" / "figures"


def zone_plate(side: int = 1024) -> np.ndarray:
    """0.5 + 0.5 cos(pi r^2 / side): the local frequency is r / side cycles per pixel (0.5 = finest at the edge)."""
    y, x = np.mgrid[0:side, 0:side] - (side - 1) / 2
    return (255 * (0.5 + 0.5 * np.cos(np.pi * (x ** 2 + y ** 2) / side)) + 0.5).astype(np.uint8)


def shrink(image: np.ndarray, size: int, method: str) -> np.ndarray:
    if method == "nearest":
        return np.asarray(Image.fromarray(image).resize((size, size), Image.NEAREST))
    if method == "bicubic, anti-aliased":  # Pillow: the filter is stretched by the reduction factor (training and app)
        return np.asarray(Image.fromarray(image).resize((size, size), Image.BICUBIC))
    x = torch.from_numpy(image.astype(np.float32))[None, None]
    out = F.interpolate(x, size=(size, size), mode=method.split(",")[0], align_corners=False, antialias=False)
    return np.clip(out[0, 0].numpy() + 0.5, 0, 255).astype(np.uint8)


def resampling(size: int = 256) -> dict:
    source = zone_plate()
    methods = ["nearest", "bilinear, no anti-aliasing", "bicubic, no anti-aliasing", "bicubic, anti-aliased"]
    y, x = np.mgrid[0:size, 0:size] - (size - 1) / 2
    radius = np.sqrt(x ** 2 + y ** 2)
    # the output grid can show detail up to 0.5 cycles per output pixel, i.e. up to radius 32 of the 256 px result;
    # from radius 48 on (1.5 times that) an ideal low-pass resize gives flat grey
    beyond = (radius >= 48) & (radius <= size / 2)
    outputs, residual = [], {}
    for method in methods:
        out = shrink(source, size, method)
        outputs.append(out)
        residual[method] = float((out[beyond].astype(np.float64) / 255).std())
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.05))
    for ax, method, out in zip(axes, methods, outputs):
        ax.imshow(out, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(method, fontsize=9, loc="center", fontweight="normal")
        ax.set_xlabel(f"residual pattern: {residual[method]:.3f}", fontsize=9, color=INK2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.subplots_adjust(wspace=0.06)
    savefig(fig, OUT / "fig_resampling.png", dpi=200)
    result = {"source_side": 1024, "output_side": size,
              "measure": "standard deviation (0-1) where the pattern is finer than the output grid can represent; "
                         "0 means no aliasing",
              "residual": residual}
    (OUT / "resampling.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def bicubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys' cubic convolution kernel, the one Pillow and the app use."""
    x = np.abs(x)
    near = ((a + 2) * x - (a + 3)) * x ** 2 + 1
    far = a * (((x - 5) * x + 8) * x - 4)
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


def kernel_figure(factor: int = 4) -> None:
    """The bicubic kernel, and the same kernel stretched by the reduction factor for anti-aliasing."""
    from domainshift.plots import CAT, style_axes
    x = np.linspace(-9, 9, 1801)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 2.9))
    a1.plot(x, bicubic(x), color=CAT[0])
    a1.set_xlim(-2.5, 2.5)
    a1.set_title("enlarging: 4 input pixels", fontsize=10)
    taps = np.arange(-1.5, 2.0, 1.0)  # input pixel centres around an output position between two of them
    a1.vlines(taps, 0, bicubic(taps), color=CAT[1], lw=1.4)
    a1.plot(taps, bicubic(taps), "o", color=CAT[1], ms=5)
    a2.plot(x, bicubic(x / factor) / factor, color=CAT[0])
    taps = np.arange(-4 * factor / 2 + 0.5, 4 * factor / 2, 1.0)
    a2.vlines(taps, 0, bicubic(taps / factor) / factor, color=CAT[1], lw=1.2)
    a2.plot(taps, bicubic(taps / factor) / factor, "o", color=CAT[1], ms=3.5)
    a2.set_title(f"shrinking {factor}x: {4 * factor} input pixels", fontsize=10)
    for ax in (a1, a2):
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        ax.set_xlabel("distance from the output position (input pixels)", fontsize=9)
        style_axes(ax)
    savefig(fig, OUT / "fig_kernel.png", dpi=200)


def augmentation_stages() -> None:
    pictures = example_images(ROOT / "result" / "gradcam" / "examples_isic.png")
    chosen = [pictures[6], pictures[4]]  # a small circular field of view, and dark corners
    titles = ["1. dermoscopy image", "2. near-black pixels", "3. surround (flood fill)", "4. filled with skin",
              "5. wider framing", "6. camera effects"]
    aug = GPUAugment(224, "smartphone")
    fig, axes = plt.subplots(len(chosen), 6, figsize=(10.5, 3.7))
    for row, picture in enumerate(chosen):
        x = torch.from_numpy(picture.copy())[None].permute(0, 3, 1, 2).float() / 255.0
        torch.manual_seed(11 + row)
        dark = (x.amax(1, keepdim=True) < 0.12)[0, 0]
        surround = GPUAugment._surround_mask(x)[0][0, 0]
        filled = GPUAugment._fill_border(x, 1.0)
        theta = aug._theta(1, x.device, True)
        scale = float(torch.sqrt(theta[0, 0, 0] ** 2 + theta[0, 0, 1] ** 2))
        while scale < 1.3:  # show the zoom-out branch (half of the draws zoom out, up to 1.7)
            theta = aug._theta(1, x.device, True)
            scale = float(torch.sqrt(theta[0, 0, 0] ** 2 + theta[0, 0, 1] ** 2))
        framed = aug._resample_skin(filled, theta)
        final = aug._smartphone_chain(framed)
        images = [x[0], dark.float(), surround.float(), filled[0], framed[0], final[0]]
        for col, image in enumerate(images):
            ax = axes[row, col]
            if image.ndim == 2:
                ax.imshow(image.numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=8.5, loc="center", fontweight="normal")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    savefig(fig, OUT / "fig_augmentation_stages.png", dpi=200)


def _plain(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.patch.set_visible(False)  # an empty cell must not hide the title of the cell to its left
    for s in ax.spines.values():
        s.set_visible(False)


def degradation_figure() -> None:
    """The eleven degradations of the study at three levels on one smartphone photo, laid out for the page.

    The same photo, seed and functions as the tall figure of ``domainshift.robustness`` (result/robustness/
    fig_degradations.png), arranged in three rows of four so that it fits the width of the report.
    """
    from domainshift.plots import INK2
    from domainshift.robustness import DEGRADATIONS, degrade
    image = example_images(ROOT / "result" / "gradcam" / "examples_pad.png")[0]
    cells = [("Original", None)] + [(label, name) for name, (label, _, _) in DEGRADATIONS.items()]
    fig = plt.figure(figsize=(7.1, 2.95))
    outer = fig.add_gridspec(3, 4, hspace=0.62, wspace=0.08, left=0.004, right=0.996, top=0.93, bottom=0.07)
    for k, (label, name) in enumerate(cells):
        inner = outer[k // 4, k % 4].subgridspec(1, 3, wspace=0.05)
        for j in range(3):
            if name is None and j != 1:
                continue
            ax = fig.add_subplot(inner[0, j])
            ax.imshow(image if name is None else degrade(image, name, j + 1, seed=12))
            _plain(ax)
            if name is not None:
                ax.set_xlabel(f"{DEGRADATIONS[name][2][j]:g}", fontsize=6.5, color=INK2, labelpad=1.5)
            if j == 1:
                ax.set_title(label, fontsize=7.5, pad=2.5)
    savefig(fig, OUT / "fig_degradations_wide.png", dpi=200)


def stages_figure() -> None:
    """Input, network input, activation map and heatmap of five photos, laid out for the page.

    The same photos and models as the tall figure of ``domainshift.robustness`` (result/robustness/fig_app_stages.png);
    needs ONNX Runtime and the models in mobile/assets/model.
    """
    from domainshift.plots import INK, INK2
    from domainshift.robustness import EXAMPLE_LABELS, AppModels, heat_overlay, synthetic_negatives
    models = AppModels(ROOT / "mobile" / "assets" / "model")
    found = {s: example_images(ROOT / "result" / "gradcam" / f"examples_{s}.png") for s in ("isic", "pad")}
    cases = [(f"ISIC test, true {EXAMPLE_LABELS['isic'][i]}", found["isic"][i]) for i in (1, 4)]
    cases += [(f"PAD-UFES-20, true {EXAMPLE_LABELS['pad'][i]}", found["pad"][i]) for i in (0, 9)]
    cases.append(("not a lesion", synthetic_negatives()["textured skin colour"]))
    headers = ["input", "network", "map 7×7", "heatmap"]
    fig = plt.figure(figsize=(7.1, 2.15))
    outer = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.07, left=0.004, right=0.996, top=0.9, bottom=0.07)
    for k, (title, image) in enumerate(cases):
        r = models(image)
        top = int(r["probs"].argmax())
        cam = r["cam"][top]
        verdict = (f"gate {r['gate']:.2f} → {models.classes[top]} {100 * r['probs'][top]:.0f}%" if r["accepted"]
                   else f"gate {r['gate']:.2f} → rejected")
        net = np.asarray(Image.fromarray(image).resize((224, 224), Image.BILINEAR))
        cells = [image, net, cam, heat_overlay(image, cam)] if r["accepted"] else [image, net, None, None]
        inner = outer[k // 3, k % 3].subgridspec(1, 4, wspace=0.04)
        for j, cell in enumerate(cells):
            ax = fig.add_subplot(inner[0, j])
            _plain(ax)
            if cell is not None:
                ax.imshow(cell, cmap="magma" if j == 2 else None, interpolation="nearest")
            elif j == 2:
                ax.text(0.5, 0.5, "not a lesion:\nnot classified", ha="center", va="center", fontsize=6.3, color=INK,
                        transform=ax.transAxes)
            if j == 0:
                ax.set_title(f"{title}\n{verdict}", fontsize=6.8, loc="left", pad=2.5, linespacing=1.2, color=INK)
            if k < 3:
                ax.set_xlabel(headers[j], fontsize=6.3, color=INK2, labelpad=1.5)
    note = fig.add_subplot(outer[1, 2])  # the sixth cell: how to read the others
    _plain(note)
    note.text(0.0, 0.62, "gate: probability that the photo shows a skin lesion\n(accepted from 0.5). Percentage: the top "
              "class of the\nclassifier. Map: class activation map of that class;\nheatmap: the map enlarged and laid "
              "over the photo.", ha="left", va="center", fontsize=6.3, color=INK2, linespacing=1.35,
              transform=note.transAxes)
    savefig(fig, OUT / "fig_app_stages_wide.png", dpi=200)


FIGURES = {"resampling": resampling, "kernel": kernel_figure, "augmentation": augmentation_stages,
           "degradations": degradation_figure, "stages": stages_figure}


def main(argv=None):
    wanted = (sys.argv[1:] if argv is None else argv) or list(FIGURES)
    unknown = [w for w in wanted if w not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure {unknown}; choose from {list(FIGURES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        result = FIGURES[name]()
        if name == "resampling":
            print("residual aliasing:", ", ".join(f"{k} {v:.3f}" for k, v in result["residual"].items()))
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
