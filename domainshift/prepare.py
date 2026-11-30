"""Dataset preparation: discovery, label harmonization, group-aware splits and image cache.

Usage
-----
    python -m domainshift.prepare --isic_root /path/to/isic2019 --pad_root /path/to/pad-ufes-20 \
        --out_dir /path/to/prep --cache_size 256

What it does
------------
1. Finds the images and label/metadata tables inside each dataset root (the Kaggle copies differ in
   folder layout, so discovery is done by content rather than by hard-coded paths).
2. Harmonizes both label spaces to the six shared classes (see ``labels.py``).
3. Builds leakage-safe splits:
     * ISIC 2019 : 70/10/20 train/val/test, grouped by ``lesion_id`` (images without one are their own group).
     * PAD-UFES-20: K stratified folds, grouped by ``patient_id`` (parsed from the file name if needed).
4. Resizes every image once (shorter side -> ``cache_size``, centre crop) into a uint8 ``.npy`` memmap, so training
   never decodes JPEG/PNG again.

Outputs in ``out_dir``: ``isic_manifest.csv``, ``pad_manifest.csv``, ``isic_<S>.npy``, ``pad_<S>.npy``,
``prep_meta.json``, ``summary.txt``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from .labels import CLASSES, CLASS_TO_IDX, ISIC_DROPPED, PAD_TO_SHARED, normalize_label

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ISIC_CLASS_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
IMAGE_COL_CANDIDATES = ["image", "image_name", "image_id", "isic_id", "img_id", "filename", "file", "name"]
TEXT_LABEL_CANDIDATES = ["diagnosis", "dx", "label", "class", "target", "diagnostic", "category"]


# --------------------------------------------------------------------------------------
# Discovery helpers
# --------------------------------------------------------------------------------------
def index_images(root: Path) -> dict[str, Path]:
    """Map file stem -> path for every image below ``root`` (first occurrence wins)."""
    found: dict[str, Path] = {}
    dup = 0
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXT and not p.name.startswith("."):
            if p.stem in found:
                dup += 1
            else:
                found[p.stem] = p
    if dup:
        print(f"  note: {dup} duplicate image stems under {root} (kept first occurrence)")
    return found


def _read_csvs(root: Path) -> list[tuple[Path, pd.DataFrame]]:
    out = []
    for p in sorted(Path(root).rglob("*.csv")):
        try:
            out.append((p, pd.read_csv(p, low_memory=False)))
        except Exception as exc:  # unreadable csv: ignore
            print(f"  note: could not read {p}: {exc}")
    return out


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lowered = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _stem(value) -> str:
    return Path(str(value)).stem


# --------------------------------------------------------------------------------------
# ISIC 2019
# --------------------------------------------------------------------------------------
def load_isic(root: Path) -> pd.DataFrame:
    """Return a DataFrame[image_id, path, label, group, age, sex, site] restricted to the six shared classes."""
    print(f"[ISIC] scanning {root}")
    images = index_images(root)
    print(f"  {len(images)} images found")
    csvs = _read_csvs(root)

    labels: pd.DataFrame | None = None  # columns image_id, label (shared class | DROP)
    # (a) one-hot ground truth table: image, MEL, NV, BCC, AK, ...
    for path, df in csvs:
        img_col = _find_col(df, IMAGE_COL_CANDIDATES)
        cls_cols = {c.upper().strip(): c for c in df.columns if c.upper().strip() in ISIC_CLASS_COLS}
        if img_col and len(cls_cols) >= 6:
            present = [k for k in ISIC_CLASS_COLS if k in cls_cols]
            vals = df[[cls_cols[k] for k in present]].to_numpy(dtype=float)
            arg = vals.argmax(1)
            valid = vals.max(1) > 0
            lab = [present[a] if v else "UNK" for a, v in zip(arg, valid)]
            labels = pd.DataFrame({"image_id": df[img_col].map(_stem), "label": lab})
            print(f"  labels: one-hot table {path.name} ({len(df)} rows, classes: {present})")
            break
    # (b) text label column
    if labels is None:
        for path, df in csvs:
            img_col = _find_col(df, IMAGE_COL_CANDIDATES)
            txt_col = _find_col(df, TEXT_LABEL_CANDIDATES)
            if img_col and txt_col:
                mapped = df[txt_col].map(normalize_label)
                if mapped.notna().mean() > 0.9:
                    labels = pd.DataFrame({"image_id": df[img_col].map(_stem), "label": mapped.fillna("DROP")})
                    print(f"  labels: text column '{txt_col}' of {path.name}")
                    break
    # (c) class-named sub folders
    if labels is None:
        rows = []
        for stem, p in images.items():
            lab = normalize_label(p.parent.name)
            if lab is not None:
                rows.append((stem, lab))
        if rows:
            labels = pd.DataFrame(rows, columns=["image_id", "label"])
            print(f"  labels: inferred from class-named folders for {len(labels)} images")
    if labels is None:
        raise SystemExit("Could not find ISIC labels (no one-hot csv, no text-label csv, no class folders). "
                         "Run scripts/inspect_datasets.py and check the layout.")

    df = labels.drop_duplicates("image_id").copy()
    df["path"] = df["image_id"].map(lambda s: str(images[s]) if s in images else None)
    missing = df["path"].isna().sum()
    if missing:
        print(f"  note: {missing} labelled rows have no image file and are dropped")
    df = df[df["path"].notna()].copy()

    # metadata: lesion_id (group), age, sex, site
    df["group"] = None
    for col in ("age", "sex", "site"):
        df[col] = None
    for path, mdf in csvs:
        img_col = _find_col(mdf, IMAGE_COL_CANDIDATES)
        les_col = _find_col(mdf, ["lesion_id", "lesion"])
        if img_col and les_col:
            m = mdf.copy()
            m["image_id"] = m[img_col].map(_stem)
            m = m.drop_duplicates("image_id").set_index("image_id")
            df["group"] = df["image_id"].map(m[les_col])
            for out, cands in (("age", ["age_approx", "age"]), ("sex", ["sex", "gender"]),
                               ("site", ["anatom_site_general", "anatom_site", "site"])):
                c = _find_col(m.reset_index(), cands)
                if c:
                    df[out] = df["image_id"].map(m[c])
            print(f"  groups: lesion_id from {path.name}")
            break
    have_group = df["group"].notna()
    print(f"  {have_group.mean() * 100:.1f}% of images carry a lesion_id; the rest become single-image groups")
    if have_group.mean() < 0.5:
        print("  WARNING: lesion-level grouping is unavailable for most ISIC images, so several photos of the same "
              "lesion/patient can end up in both train and test (optimistic in-domain numbers). Mention this in the report.")
    df["group"] = np.where(have_group, df["group"].astype(str), "img::" + df["image_id"])

    n_before = len(df)
    drop = df["label"].isin(list(ISIC_DROPPED) + ["DROP"])
    print(f"  dropping {int(drop.sum())} images of classes outside the shared space ({', '.join(ISIC_DROPPED)})")
    df = df[~drop].copy()
    df = df[df["label"].isin(CLASSES)].copy()
    assert len(df) > 0, "no ISIC images left after label harmonization"
    print(f"  kept {len(df)} / {n_before} images")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# PAD-UFES-20
# --------------------------------------------------------------------------------------
_PAD_NAME = re.compile(r"PAT_(\d+)_(\d+)_(\d+)", re.IGNORECASE)


def load_pad(root: Path) -> pd.DataFrame:
    """Return a DataFrame[image_id, path, label, group, ...] for PAD-UFES-20."""
    print(f"[PAD-UFES-20] scanning {root}")
    images = index_images(root)
    print(f"  {len(images)} images found")
    meta = None
    for path, df in _read_csvs(root):
        img_col = _find_col(df, ["img_id", "image", "image_id", "filename"])
        dx_col = _find_col(df, ["diagnostic", "diagnosis", "dx", "label"])
        if img_col and dx_col:
            meta = (path, df, img_col, dx_col)
            break
    rows = []
    if meta is not None:
        path, df, img_col, dx_col = meta
        print(f"  labels: {path.name} ({len(df)} rows)")
        pat_col = _find_col(df, ["patient_id", "patient"])
        les_col = _find_col(df, ["lesion_id", "lesion"])
        for _, r in df.iterrows():
            stem = _stem(r[img_col])
            if stem not in images:
                continue
            dx = str(r[dx_col]).strip().upper()
            shared = PAD_TO_SHARED.get(dx) or normalize_label(dx)
            if shared in (None, "DROP"):
                continue
            m = _PAD_NAME.search(stem)
            patient = str(r[pat_col]) if pat_col else (f"PAT_{m.group(1)}" if m else None)
            rows.append({
                "image_id": stem, "path": str(images[stem]), "label": shared, "group": patient,
                "lesion_id": str(r[les_col]) if les_col else None,
                "age": r.get("age"), "sex": r.get("gender", r.get("sex")), "site": r.get("region"),
                "fitzpatrick": r.get("fitspatrick", r.get("fitzpatrick")),
            })
    else:  # no csv: class-named folders + patient id parsed from file name
        print("  no metadata csv found; using class-named folders and PAT_<patient>_... file names")
        for stem, p in images.items():
            lab = normalize_label(p.parent.name)
            m = _PAD_NAME.search(stem)
            if lab in CLASSES:
                rows.append({"image_id": stem, "path": str(p), "label": lab,
                             "group": f"PAT_{m.group(1)}" if m else f"img::{stem}",
                             "lesion_id": f"{m.group(1)}_{m.group(2)}" if m else None})
    if not rows:
        raise SystemExit("Could not build the PAD-UFES-20 table. Run scripts/inspect_datasets.py and check the layout.")
    out = pd.DataFrame(rows)
    if out["group"].isna().any():
        print(f"  note: {int(out['group'].isna().sum())} images without patient id -> single-image groups")
        out["group"] = out["group"].fillna("img::" + out["image_id"])
    print(f"  kept {len(out)} images from {out['group'].nunique()} patients")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------
def group_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    """Stratified (by class) group (by patient/lesion) K-fold assignment."""
    fold = np.full(len(df), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(sgkf.split(df, df["label_idx"], df["group"])):
        fold[te] = k
    assert (fold >= 0).all()
    return fold


def assign_isic_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """70 / 10 / 20 train / val / test, no lesion shared between splits."""
    fold = group_folds(df, 10, seed)
    df["split"] = np.where(fold < 2, "test", np.where(fold == 2, "val", "train"))
    return df


# --------------------------------------------------------------------------------------
# Image cache
# --------------------------------------------------------------------------------------
def _load_resize(args):
    path, size = args
    try:
        img = Image.open(path)
        if img.format == "JPEG":
            img.draft("RGB", (size, size))  # fast DCT-domain downscale, result is still >= size
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = ImageOps.fit(img, (size, size), method=Image.BICUBIC, centering=(0.5, 0.5))
        return np.asarray(img, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: failed to read {path}: {exc}", file=sys.stderr)
        return None


def build_cache(paths: list[str], size: int, out_file: Path, workers: int) -> np.ndarray:
    """Decode+resize all images into a uint8 memmap (N,S,S,3). Returns a boolean ``ok`` mask."""
    n = len(paths)
    arr = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    ok = np.zeros(n, dtype=bool)
    jobs = [(p, size) for p in paths]
    try:
        from tqdm import tqdm
        wrap = lambda it: tqdm(it, total=n, desc=f"cache {out_file.name}", mininterval=5)  # noqa: E731
    except ImportError:  # pragma: no cover
        wrap = lambda it: it  # noqa: E731
    if workers > 1:
        with mp.Pool(workers) as pool:
            for i, a in wrap(enumerate(pool.imap(_load_resize, jobs, chunksize=16))):
                if a is not None:
                    arr[i] = a
                    ok[i] = True
    else:
        for i, a in wrap(enumerate(map(_load_resize, jobs))):
            if a is not None:
                arr[i] = a
                ok[i] = True
    arr.flush()
    del arr
    return ok


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def _count_table(df: pd.DataFrame, by: str) -> str:
    t = pd.crosstab(df["label"], df[by]).reindex(CLASSES).fillna(0).astype(int)
    t["total"] = t.sum(axis=1)
    t.loc["TOTAL"] = t.sum(axis=0)
    return t.to_string()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isic_root", type=str, help="folder containing the ISIC 2019 images + csv files")
    ap.add_argument("--pad_root", type=str, help="folder containing the PAD-UFES-20 images + metadata.csv")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--cache_size", type=int, default=256, help="stored image side in pixels")
    ap.add_argument("--n_folds", type=int, default=5, help="PAD-UFES-20 patient-level folds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2)))
    ap.add_argument("--limit_per_class", type=int, default=0, help="debug: keep at most N images per class")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "prep_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"files": {}}
    summary: list[str] = []

    for name, root, loader in (("isic", args.isic_root, load_isic), ("pad", args.pad_root, load_pad)):
        if not root:
            continue
        df = loader(Path(root))
        if args.limit_per_class:
            df = df.groupby("label", group_keys=False).head(args.limit_per_class).reset_index(drop=True)
        df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(int)
        if name == "isic":
            df = assign_isic_splits(df, args.seed)
            by = "split"
        else:
            df["fold"] = group_folds(df, args.n_folds, args.seed)
            by = "fold"

        cache_file = out / f"{name}_{args.cache_size}.npy"
        ok = build_cache(df["path"].tolist(), args.cache_size, cache_file, args.workers)
        df["idx"] = np.arange(len(df))
        if not ok.all():
            print(f"  dropping {int((~ok).sum())} unreadable images")
            df = df[ok].copy()
        df = df.reset_index(drop=True)
        cols = ["idx", "image_id", "path", "label", "label_idx", "group", by] + \
               [c for c in df.columns if c not in {"idx", "image_id", "path", "label", "label_idx", "group", by}]
        df[cols].to_csv(out / f"{name}_manifest.csv", index=False)
        meta["files"][name] = cache_file.name

        # leakage check: no group may appear in two splits/folds
        leaks = df.groupby("group")[by].nunique()
        assert (leaks == 1).all(), f"{name}: groups shared between {by} partitions"
        summary.append(f"== {name.upper()}: {len(df)} images, {df['group'].nunique()} groups ==")
        summary.append(_count_table(df, by))
        summary.append("")

    meta.update({"cache_size": args.cache_size, "classes": CLASSES, "n_folds": args.n_folds, "seed": args.seed,
                 "pillow": PIL.__version__})  # the resize of the cache (the Android app repeats it)
    meta_path.write_text(json.dumps(meta, indent=2))
    text = "\n".join(summary)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nPrepared data written to {out}")


if __name__ == "__main__":
    main()
