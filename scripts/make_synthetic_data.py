"""Generate a tiny synthetic stand-in for ISIC 2019 and PAD-UFES-20 (same folder/CSV layout as the real data).

Only for testing the code path end-to-end without the real datasets: lesions are coloured blobs whose
appearance depends on the class, rendered "dermoscopically" (large lesion, black circular vignette, sharp) for the
ISIC-like data and "smartphone-like" (small lesion, uneven light, blur, noise, colour cast, non-square) for the
PAD-like data, so the domain shift is real, just easy to see.

    python scripts/make_synthetic_data.py --out /tmp/synth --n_isic 600 --n_pad 240
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

# class -> (lesion rgb, speckle rgb, speckle density)
STYLE = {
    "AK": ((220, 120, 110), (240, 200, 190), 0.10),
    "BCC": ((232, 172, 172), (70, 80, 120), 0.05),
    "MEL": ((55, 32, 30), (40, 70, 130), 0.20),
    "NV": ((135, 85, 55), (110, 65, 40), 0.02),
    "SCC": ((200, 70, 60), (235, 205, 120), 0.18),
    "BKL": ((192, 152, 102), (225, 205, 160), 0.15),
    "DF": ((170, 110, 100), (215, 190, 180), 0.04),
    "VASC": ((150, 30, 60), (220, 60, 90), 0.08),
}


def blob_mask(h, w, cx, cy, rx, ry, rng, wobble):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2((yy - cy) / ry, (xx - cx) / rx)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    k = 1 + wobble * (np.sin(3 * ang + rng.uniform(0, 6)) * 0.5 + np.sin(5 * ang + rng.uniform(0, 6)) * 0.3)
    return np.clip((k - r) * 6, 0, 1)


def render(cls, rng, size, domain):
    h = w = size
    if domain == "pad":
        w = int(size * rng.uniform(0.75, 1.0))
    skin = np.array([rng.uniform(170, 235), rng.uniform(120, 190), rng.uniform(100, 170)], dtype=np.float32)
    img = np.ones((h, w, 3), dtype=np.float32) * skin
    img += rng.normal(0, 6, (h, w, 3))
    base, spk, dens = STYLE[cls]
    scale = rng.uniform(0.32, 0.46) if domain == "isic" else rng.uniform(0.12, 0.28)
    cx, cy = w * rng.uniform(0.45, 0.55), h * rng.uniform(0.45, 0.55)
    wobble = 0.25 if cls in ("MEL", "SCC") else 0.08
    m = blob_mask(h, w, cx, cy, w * scale, h * scale * rng.uniform(0.8, 1.0), rng, wobble)[..., None]
    lesion = np.ones((h, w, 3), dtype=np.float32) * np.array(base, dtype=np.float32)
    dots = (rng.random((h, w, 1)) < dens).astype(np.float32)
    lesion = lesion * (1 - dots) + dots * np.array(spk, dtype=np.float32)
    lesion += rng.normal(0, 8, (h, w, 3))
    img = img * (1 - m) + lesion * m

    if domain == "isic":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        img = img * (r < 0.97)[..., None]  # dermoscope vignette: black corners
        img = np.clip(img * rng.uniform(0.95, 1.1), 0, 255)
        return Image.fromarray(img.astype(np.uint8))

    # smartphone-like degradations
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phi = rng.uniform(0, 6.28)
    ramp = 1 + rng.uniform(0.1, 0.4) * (np.cos(phi) * (xx / w - 0.5) + np.sin(phi) * (yy / h - 0.5)) * 2
    img = img * ramp[..., None] * np.array([rng.uniform(0.9, 1.1), 1.0, rng.uniform(0.9, 1.1)], dtype=np.float32)
    if rng.random() < 0.25:
        d2 = ((xx - rng.uniform(0.2, 0.8) * w) ** 2 + (yy - rng.uniform(0.2, 0.8) * h) ** 2)
        img = img + 120 * np.exp(-d2 / (2 * (0.06 * w) ** 2))[..., None]
    img = np.clip(img + rng.normal(0, 7, img.shape), 0, 255)
    pil = Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.6)))
    return pil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_isic", type=int, default=600)
    ap.add_argument("--n_pad", type=int, default=240)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)

    # ---------------- ISIC-like -----------------
    isic_dir = out / "isic2019" / "ISIC_2019_Training_Input" / "ISIC_2019_Training_Input"
    isic_dir.mkdir(parents=True, exist_ok=True)
    classes = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    probs = np.array([0.15, 0.40, 0.12, 0.06, 0.10, 0.06, 0.06, 0.05])
    labels = rng.choice(len(classes), size=a.n_isic, p=probs / probs.sum())
    rows, meta = [], []
    lesion_counter = 0
    i = 0
    while i < a.n_isic:
        k = int(rng.integers(1, 4))  # images of the same lesion
        has_id = rng.random() < 0.7
        lesion_counter += 1
        for _ in range(k):
            if i >= a.n_isic:
                break
            name = f"ISIC_{i:07d}"
            c = classes[labels[i]]
            render(c, rng, a.size, "isic").save(isic_dir / f"{name}.jpg", quality=92)
            onehot = {cl: float(cl == c) for cl in classes}
            rows.append({"image": name, **onehot, "UNK": 0.0})
            meta.append({"image": name, "age_approx": int(rng.integers(20, 85)), "anatom_site_general": "torso",
                         "lesion_id": f"HAM_{lesion_counter:07d}" if has_id else np.nan,
                         "sex": rng.choice(["male", "female"])})
            i += 1
    pd.DataFrame(rows).to_csv(out / "isic2019" / "ISIC_2019_Training_GroundTruth.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "isic2019" / "ISIC_2019_Training_Metadata.csv", index=False)

    # ---------------- PAD-like -----------------
    pad_classes = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    to_shared = {"ACK": "AK", "BCC": "BCC", "MEL": "MEL", "NEV": "NV", "SCC": "SCC", "SEK": "BKL"}
    pp = np.array([0.30, 0.30, 0.06, 0.12, 0.10, 0.12])
    for part in (1, 2):
        (out / "pad" / "images" / f"imgs_part_{part}" / f"imgs_part_{part}").mkdir(parents=True, exist_ok=True)
    mrows = []
    j, pid = 0, 0
    while j < a.n_pad:
        pid += 1
        for lesion in range(1, int(rng.integers(1, 3)) + 1):
            c = pad_classes[rng.choice(len(pad_classes), p=pp / pp.sum())]
            for im in range(1, int(rng.integers(1, 3)) + 1):
                if j >= a.n_pad:
                    break
                part = 1 + j % 2
                name = f"PAT_{1000 + pid}_{lesion}_{rng.integers(100, 999)}.png"
                render(to_shared[c], rng, a.size, "pad").save(
                    out / "pad" / "images" / f"imgs_part_{part}" / f"imgs_part_{part}" / name)
                mrows.append({"patient_id": f"PAT_{1000 + pid}", "lesion_id": lesion, "smoke": False, "age": int(rng.integers(30, 85)),
                              "gender": rng.choice(["MALE", "FEMALE"]), "fitspatrick": rng.choice([1, 2, 3, 4]),
                              "region": "ARM", "diagnostic": c, "img_id": name, "biopsed": bool(rng.random() < 0.5)})
                j += 1
    pd.DataFrame(mrows).to_csv(out / "pad" / "metadata.csv", index=False)
    print(f"synthetic data written to {out}: {a.n_isic} ISIC-like and {j} PAD-like images")


if __name__ == "__main__":
    main()
