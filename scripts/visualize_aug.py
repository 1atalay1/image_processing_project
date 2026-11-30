"""Save a picture that shows what the augmentations do to ISIC images next to real PAD-UFES-20 images.

    python scripts/visualize_aug.py --prep_dir prep --out aug_preview.png
Rows: original ISIC | standard augmentation | smartphone-style augmentation (x2 draws) | real PAD-UFES-20 smartphone images.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from domainshift.augment import GPUAugment  # noqa: E402
from domainshift.data import load_domain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--out", default="aug_preview.png")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    isic, pad = load_domain(a.prep_dir, "isic"), load_domain(a.prep_dir, "pad")
    tr = isic.df[isic.df["split"] == "train"]
    pick = tr.iloc[rng.permutation(len(tr))[:a.n]]["idx"].to_numpy()
    ppick = pad.df.iloc[rng.permutation(len(pad.df))[:a.n]]["idx"].to_numpy()
    arr_i, arr_p = np.load(isic.arr_path, mmap_mode="r"), np.load(pad.arr_path, mmap_mode="r")
    xi = torch.from_numpy(np.stack([arr_i[i] for i in pick]))
    xp = torch.from_numpy(np.stack([arr_p[i] for i in ppick]))
    std, phone = GPUAugment(a.size, "standard"), GPUAugment(a.size, "smartphone")
    rows = [("ISIC original", GPUAugment(a.size, "eval")(xi)), ("standard aug.", std(xi)),
            ("smartphone aug. (draw 1)", phone(xi)), ("smartphone aug. (draw 2)", phone(xi)),
            ("real PAD-UFES-20", GPUAugment(a.size, "eval")(xp))]
    fig, axes = plt.subplots(len(rows), a.n, figsize=(1.6 * a.n, 1.75 * len(rows)))
    for r, (name, t) in enumerate(rows):
        for c in range(a.n):
            axes[r, c].imshow(t[c].permute(1, 2, 0).numpy())
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, fontsize=9, loc="left")
    fig.subplots_adjust(wspace=0.03, hspace=0.25)
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
