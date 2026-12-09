"""Run the app's two models on one photo on a computer: the same stages the phone goes through.

    python scripts/predict_photo.py ceng471/demo/lesion.jpg
    python scripts/predict_photo.py photo.jpg --out stages.png

Prints the lesion-gate decision and the six class probabilities and saves a picture of the stages: input photo, centre
square (256 px), network input (224 px), 7x7 class activation map and heatmap. Needs NumPy, Pillow and ONNX Runtime;
the models are read from mobile/assets/model. The classifier is not run if the gate rejects the photo, as in the app.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from domainshift.robustness import AppModels, heat_overlay  # noqa: E402

PANEL = 256


def prepare(path: Path) -> tuple[Image.Image, np.ndarray]:
    """EXIF orientation, RGB, centre square, anti-aliased bicubic resize to 256 px (as the app and the training)."""
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    square = ImageOps.fit(photo, (PANEL, PANEL), method=Image.BICUBIC, centering=(0.5, 0.5))
    return photo, np.asarray(square, dtype=np.uint8)


def _font(size: int):
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _map_image(cam: np.ndarray) -> Image.Image:
    """The 7x7 map as grey squares (white = strongest evidence)."""
    values = (255 * cam / max(float(cam.max()), 1e-8)).astype(np.uint8)
    return Image.fromarray(values).resize((PANEL, PANEL), Image.NEAREST).convert("RGB")


def stages(photo: Image.Image, square: np.ndarray, result: dict, classes: list[str]) -> Image.Image:
    shown = ImageOps.contain(photo, (PANEL, PANEL))
    canvas_input = Image.new("RGB", (PANEL, PANEL), "white")
    canvas_input.paste(shown, ((PANEL - shown.width) // 2, (PANEL - shown.height) // 2))
    network = Image.fromarray(square).resize((224, 224), Image.BILINEAR)
    canvas_network = Image.new("RGB", (PANEL, PANEL), "white")
    canvas_network.paste(network, (16, 16))
    panels = [("1. photo", canvas_input), ("2. centre square 256", Image.fromarray(square)),
              ("3. network input 224", canvas_network)]
    if result["accepted"]:
        top = int(result["probs"].argmax())
        cam = result["cam"][top]
        panels += [("4. activation map 7x7", _map_image(cam)),
                   ("5. heatmap", Image.fromarray(heat_overlay(square, cam)))]
    gap, head, bars = 12, 34, 24 * len(classes) + 44
    width = len(panels) * PANEL + (len(panels) + 1) * gap
    sheet = Image.new("RGB", (max(width, 760), head + PANEL + bars), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (title, panel) in enumerate(panels):
        x = gap + i * (PANEL + gap)
        draw.text((x, 8), title, fill="black", font=_font(17))
        sheet.paste(panel, (x, head))
    y = head + PANEL + 10
    verdict = f"lesion gate: {result['gate']:.3f} ->  " + ("skin lesion" if result["accepted"] else
                                                          "no skin lesion found, not classified")
    draw.text((gap, y), verdict, fill="black", font=_font(18))
    if result["accepted"]:
        for row, i in enumerate(np.argsort(-result["probs"])):
            top_y = y + 32 + 24 * row
            p = float(result["probs"][i])
            draw.text((gap, top_y), classes[i], fill="black", font=_font(16))
            draw.rectangle([70, top_y + 3, 70 + int(420 * p), top_y + 19], fill=(0, 105, 115))
            draw.text((80 + int(420 * p), top_y), f"{100 * p:.1f}%", fill="black", font=_font(16))
    return sheet


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("--model_dir", type=Path, default=ROOT / "mobile" / "assets" / "model")
    ap.add_argument("--out", type=Path, default=None, help="stage picture (default: <photo>_stages.png here)")
    args = ap.parse_args(argv)

    models = AppModels(args.model_dir)
    photo, square = prepare(args.photo)
    result = models(square)
    print(f"photo: {args.photo.name} ({photo.width} x {photo.height})")
    print(f"lesion gate: {result['gate']:.4f} (threshold {models.gate_info['threshold']}) -> "
          f"{'accepted' if result['accepted'] else 'no skin lesion found'}")
    if result["accepted"]:
        for i in np.argsort(-result["probs"]):
            print(f"  {models.classes[i]:4s} {100 * result['probs'][i]:5.1f}%")
    out = args.out or Path(f"{args.photo.stem}_stages.png")
    stages(photo, square, result, models.classes).save(out)
    print(f"stages saved to {out}")
    print("Research prototype, not a medical device.")


if __name__ == "__main__":
    main()
