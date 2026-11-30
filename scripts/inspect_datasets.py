"""Print the structure of the dataset folders (tree summary, csv columns / heads, image sizes).

    python scripts/inspect_datasets.py /path/to/isic2019 /path/to/pad-ufes-20

Paste the output to the person debugging the pipeline if `domainshift.prepare` cannot find labels or images.
Only needs pandas and Pillow.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def inspect(root: Path, max_depth: int = 4):
    print("=" * 100)
    print(f"ROOT: {root}")
    print("=" * 100)
    if not root.exists():
        print("  (does not exist)")
        return
    per_dir = defaultdict(Counter)
    examples = defaultdict(list)
    imgs, csvs = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        per_dir[p.parent][p.suffix.lower() or "(none)"] += 1
        if len(examples[p.parent]) < 3:
            examples[p.parent].append(p.name)
        if p.suffix.lower() in IMG_EXT:
            imgs.append(p)
        elif p.suffix.lower() == ".csv":
            csvs.append(p)
    print("\n-- folders (files by extension, first file names) --")
    for d in sorted(per_dir):
        depth = len(d.relative_to(root).parts)
        if depth <= max_depth:
            print(f"  {d.relative_to(root) if d != root else '.'}: {dict(per_dir[d])}  e.g. {examples[d]}")
    print(f"\n-- {len(imgs)} images in total --")
    sizes = Counter()
    for p in imgs[:: max(1, len(imgs) // 40)][:40]:
        try:
            with Image.open(p) as im:
                sizes[(im.size, im.mode)] += 1
        except Exception as exc:  # noqa: BLE001
            sizes[("unreadable", str(exc)[:30])] += 1
    print("  sampled sizes (w,h)/mode:", dict(sizes))
    for c in csvs:
        print(f"\n-- CSV {c.relative_to(root)} --")
        try:
            df = pd.read_csv(c, low_memory=False)
        except Exception as exc:  # noqa: BLE001
            print("  unreadable:", exc)
            continue
        print(f"  shape={df.shape}")
        print(f"  columns={list(df.columns)}")
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 30):
            print(df.head(3).to_string())
        for col in df.columns:
            if df[col].nunique() <= 12 and len(df) > 12:
                print(f"  value_counts[{col}]: {df[col].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        inspect(Path(arg))
