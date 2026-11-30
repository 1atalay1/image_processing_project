"""Create reference data for the Dart preprocessing tests with the *training* code (domainshift/prepare.py).

    python mobile/tool/make_goldens.py          # run from the repository root (needs numpy and Pillow)

For every case it writes the input photo and the 256x256 image that training would have used (Pillow's ImageOps.fit),
so test/preprocess_test.dart can check that the app produces exactly the same pixels.

Use Pillow 11 or 12 (``pip install "pillow<13"``). Pillow 13 resizes some very tall images vertically first, which
changes a few grey levels; the app follows the horizontal-first order of Pillow <= 12.
"""
import json
import sys
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from domainshift.prepare import _load_resize  # noqa: E402  the exact function used to build the training cache

OUT = ROOT / "mobile" / "test" / "golden"


def picture(width: int, height: int, seed: int, noise: float = 6, step: int = 1) -> Image.Image:
    """Fine detail (stripes, noise, hard edges) so that any resampling difference shows. step quantizes the grey
    levels, which keeps the PNG of the large case small."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.stack([128 + 110 * np.sin(xx / 3.1), 128 + 100 * np.cos(yy / 2.3), 128 + 90 * np.sin((xx + yy) / 5.7)], -1)
    img[(xx - width * 0.55) ** 2 + (yy - height * 0.45) ** 2 < (0.2 * min(width, height)) ** 2] = (90, 40, 30)
    img += rng.normal(0, noise, img.shape)
    img = np.round(img / step) * step
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main():
    if int(PIL.__version__.split(".")[0]) >= 13:
        raise SystemExit(f"Pillow {PIL.__version__}: use pillow<13 to create the references (see the module docstring)")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()
    cases = []
    # (name, width, height): landscape, portrait, odd crop offsets (.5), large downscale, upscale, exact size
    for i, (name, w, h) in enumerate([("landscape", 640, 480), ("portrait", 301, 538), ("odd_offset", 331, 300),
                                      ("large", 1200, 900), ("small_upscaled", 150, 200), ("same_size", 256, 256)]):
        path = OUT / f"{name}.png"
        picture(w, h, i, **({"noise": 0, "step": 16} if name == "large" else {})).save(path, optimize=True)
        Image.fromarray(_load_resize((str(path), 256))).save(OUT / f"{name}.expected.png", optimize=True)
        cases.append({"name": name, "width": w, "height": h, "tolerance": 0})
    # EXIF orientation 6 (rotate 90 degrees clockwise): JPEG decoders may differ by a few grey levels
    photo = picture(520, 390, 99).resize((520, 390))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = OUT / "exif_rotated.jpg"
    photo.save(path, quality=95, exif=exif.tobytes())
    Image.fromarray(_load_resize((str(path), 256))).save(OUT / "exif_rotated.expected.png", optimize=True)
    cases.append({"name": "exif_rotated", "file": "exif_rotated.jpg", "width": 390, "height": 520, "tolerance": 3})
    (OUT / "cases.json").write_text(json.dumps({"size": 256, "pillow": PIL.__version__, "cases": cases}, indent=2))
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {len(cases)} cases to {OUT} ({total / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
