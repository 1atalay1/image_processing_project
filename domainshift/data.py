"""Loading the prepared data: manifests, memmap image cache, loaders, class weights, target subsets."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class Split:
    """A set of cached images. ``idx`` are row numbers into the uint8 memmap ``arr_path``."""
    arr_path: str
    idx: np.ndarray
    y: np.ndarray       # int labels (-1 where unknown / deliberately hidden)
    groups: np.ndarray  # patient / lesion id (object array)
    ids: np.ndarray     # image ids

    def __len__(self):
        return len(self.idx)

    def hide_labels(self) -> "Split":
        """Unlabeled copy (used for the unsupervised target domain in DANN)."""
        return Split(self.arr_path, self.idx, np.full_like(self.y, -1), self.groups, self.ids)


@dataclass
class Domain:
    name: str
    df: pd.DataFrame
    arr_path: str

    def split(self, mask) -> Split:
        d = self.df[np.asarray(mask)]
        return Split(self.arr_path, d["idx"].to_numpy(), d["label_idx"].to_numpy(),
                     np.asarray(d["group"].astype(str).tolist(), dtype=str),
                     np.asarray(d["image_id"].astype(str).tolist(), dtype=str))

    def all(self) -> Split:
        return self.split(np.ones(len(self.df), dtype=bool))


def select_split(domain: Domain, spec: str) -> Split:
    """Named subsets: ISIC 'train'|'val'|'test'|'all'; PAD 'all' | 'fold<K>' (one test fold) | 'pool<K>' (all but fold K)."""
    df = domain.df
    if spec == "all":
        return domain.all()
    if domain.name == "isic" and spec in ("train", "val", "test"):
        return domain.split(df["split"] == spec)
    m = re.fullmatch(r"(fold|pool)(\d+)", spec)
    if domain.name == "pad" and m:
        k = int(m.group(2))
        return domain.split(df["fold"] == k if m.group(1) == "fold" else df["fold"] != k)
    raise ValueError(f"unknown split '{spec}' for domain '{domain.name}'")


def load_meta(prep_dir) -> dict:
    return json.loads((Path(prep_dir) / "prep_meta.json").read_text())


def load_domain(prep_dir, name: str) -> Domain:
    prep_dir = Path(prep_dir)
    meta = load_meta(prep_dir)
    df = pd.read_csv(prep_dir / f"{name}_manifest.csv")
    return Domain(name, df, str(prep_dir / meta["files"][name]))


class ArrayDataset(Dataset):
    """Yields (uint8 HWC image tensor, int label). The memmap is opened lazily per worker process."""

    def __init__(self, split: Split):
        self.split = split
        self._arr = None

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = np.load(self.split.arr_path, mmap_mode="r")
        img = torch.from_numpy(np.array(self._arr[self.split.idx[i]]))  # copy out of the read-only memmap
        return img, int(self.split.y[i])


def make_loader(split: Split, batch_size: int, shuffle: bool, drop_last: bool = False, num_workers: int = 0) -> DataLoader:
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    if num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ArrayDataset(split), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **kw)


def infinite(loader: DataLoader):
    """Endless batch iterator (reshuffles on every pass)."""
    while True:
        for batch in loader:
            yield batch


def class_weights(y: np.ndarray, num_classes: int, mode: str = "sqrt") -> torch.Tensor:
    """'none' | 'sqrt' (square root of inverse frequency) | 'balanced' (inverse frequency)."""
    counts = np.bincount(y[y >= 0], minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    if mode == "none":
        w = np.ones_like(w)
    elif mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"unknown class-weight mode {mode}")
    return torch.tensor(w, dtype=torch.float32)


def sample_target_subset(pool: pd.DataFrame, size, mode: str, seed: int) -> pd.DataFrame:
    """Draw the small labeled target subset used for fine-tuning.

    mode 'per_class': ``size`` images per class (all of a class if it has fewer); size 'all' keeps everything.
    mode 'fraction' : a stratified random ``size`` fraction (0<size<=1) of the pool.
    """
    if str(size) == "all":
        return pool
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in pool.groupby("label_idx"):
        if mode == "per_class":
            n = min(int(size), len(g))
        elif mode == "fraction":
            n = max(1, int(round(float(size) * len(g))))
        else:
            raise ValueError(mode)
        parts.append(g.iloc[rng.permutation(len(g))[:n]])
    return pd.concat(parts)
