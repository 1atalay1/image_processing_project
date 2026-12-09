"""The "gate": is this a close-up of a skin lesion? It runs before the six-class classifier.

The classifier only knows six lesion types, so it gives one of them to any photo, even a car. The gate is a separate,
small network (MobileNetV3-Small, ImageNet start) that says "lesion photo" or "not a lesion photo"; the app runs the
classifier only when the gate accepts.

Data (colab_gate.ipynb downloads it)
    lesion       PAD-UFES-20 smartphone photos; MILK10k clinical close-ups and dermoscopy
    not lesion   COCO photos (objects, vehicles, scenes, people); 11k Hands: whole hands and zoomed skin patches;
                 FairFace: faces and zoomed skin patches; corner patches of nevus photos (healthy skin next to a mole)
    test only    Imagenette and flower photos: kinds of pictures never used for training or the threshold

Splits are by patient / lesion / person (70/10/20). The threshold is chosen on the validation lesion photos so that at
least 99% of them are accepted (and never above 0.5); every rate is then measured on the test part.

    python -m domainshift.gate --pad PAD --milk MILK --hands HANDS --faces fairface.parquet --coco val2017 \
        --imagenette imagenette2-160/val --flowers flower_photos --out gate_out

Writes gate.onnx (input "pixels" uint8 [1,256,256,3], the same image the classifier gets; output "lesion_probability"
[1,1]), gate_info.json (threshold, measured rates), gate_parity.json (test input for the app's self-check) and
gate_report.json. This module only depends on augment.py, so the notebook can ship it without the rest of the package.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import math
import multiprocessing as mp
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from .augment import GPUAugment, _gaussian_blur, jpeg_approx

SIZE = 256          # cached image side; the app gives the gate the same image as the classifier
INPUT = 224         # network input
TARGET_ACCEPT = 0.99  # share of validation lesion photos that must be accepted
MAX_THRESHOLD = 0.5
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
LESION_SOURCES = ("pad", "milk_clinical", "milk_dermoscopy")
HEALTHY_SKIN_SOURCES = ("hand", "hand_patch", "face", "face_patch", "skin_patch")
UNSEEN_SOURCES = ("imagenette", "flowers")
# share of every training batch drawn from each source (lesion and not-lesion get half each)
SAMPLING = {"pad": 0.25, "milk_clinical": 0.15, "milk_dermoscopy": 0.10,
            "object": 0.17, "hand": 0.07, "hand_patch": 0.11, "face": 0.05, "face_patch": 0.07, "skin_patch": 0.03}


@dataclass
class Item:
    src: object          # file path (str) or encoded image bytes
    label: int           # 1 = lesion photo, 0 = not
    source: str
    group: str           # patient / lesion / person; never split over two parts
    box: tuple | None = None   # relative crop (x0, y0, x1, y1) taken before resizing
    patch_seed: int | None = None  # pick a skin patch inside the photo (hands: avoids the white background)
    split: str = ""


# ------------------------------------------------------------------------------------------- reading images
def open_rgb(src) -> Image.Image:
    img = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    return ImageOps.exif_transpose(img).convert("RGB")


def skin_patch_box(img: Image.Image, seed: int) -> tuple:
    """A random square (12-30% of the short side) that is not mostly white background, near the centre."""
    rng = np.random.default_rng(seed)
    small = np.asarray(img.resize((200, max(1, round(200 * img.height / img.width)))), dtype=np.float32)
    h, w = small.shape[:2]
    best, best_white = (0.35, 0.35, 0.65, 0.65), 2.0
    for _ in range(30):
        side = rng.uniform(0.12, 0.30) * min(w, h)
        x0, y0 = rng.uniform(0.1, 0.9) * w - side / 2, rng.uniform(0.1, 0.9) * h - side / 2
        x0, y0 = float(np.clip(x0, 0, w - side)), float(np.clip(y0, 0, h - side))
        patch = small[int(y0):int(y0 + side) + 1, int(x0):int(x0 + side) + 1]
        white = float((patch.min(axis=2) > 200).mean())
        if white < best_white:
            best, best_white = (x0 / w, y0 / h, (x0 + side) / w, (y0 + side) / h), white
        if white < 0.03:
            break
    return best


def load_square(item: Item, size: int = SIZE) -> np.ndarray:
    """EXIF orientation, RGB, optional crop, centre square, bicubic resize: as the classifier's cache and the app."""
    if item.box is None and item.patch_seed is None and isinstance(item.src, str):
        img = Image.open(item.src)
        if img.format == "JPEG":
            img.draft("RGB", (size, size))  # same fast downscale as prepare.py
        img = ImageOps.exif_transpose(img).convert("RGB")
    else:
        img = open_rgb(item.src)
    box = item.box if item.patch_seed is None else skin_patch_box(img, item.patch_seed)
    if box is not None:
        x0, y0, x1, y1 = box
        img = img.crop((round(x0 * img.width), round(y0 * img.height), round(x1 * img.width), round(y1 * img.height)))
    return np.asarray(ImageOps.fit(img, (size, size), method=Image.BICUBIC, centering=(0.5, 0.5)), dtype=np.uint8)


def _load_or_none(item):
    try:
        return load_square(item)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is skipped, not fatal
        print(f"  skipped {item.source} image: {exc}")
        return None


# ------------------------------------------------------------------------------------------- collecting the data
def _images(root) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))


def _corner_boxes(side: float = 0.3) -> list[tuple]:
    return [(0, 0, side, side), (1 - side, 0, 1, side), (0, 1 - side, side, 1), (1 - side, 1 - side, 1, 1)]


def collect_pad(root) -> list[Item]:
    import pandas as pd
    table = None
    for csv in sorted(Path(root).rglob("*.csv")):
        df = pd.read_csv(csv)
        if {"img_id", "patient_id", "diagnostic"} <= set(df.columns):
            table = df
            break
    if table is None:
        raise SystemExit(f"PAD-UFES-20 metadata.csv (img_id, patient_id, diagnostic) not found under {root}")
    files = {p.name: p for p in _images(root)}
    items = []
    for row in table.itertuples():
        path = files.get(str(row.img_id))
        if path is None:
            continue
        group = f"pad:{row.patient_id}"
        items.append(Item(str(path), 1, "pad", group))
        if str(row.diagnostic).upper() == "NEV":  # small moles: the corners are healthy skin
            items += [Item(str(path), 0, "skin_patch", group, box=b) for b in _corner_boxes()]
    return items


def collect_milk(root) -> list[Item]:
    import pandas as pd
    tables = [pd.read_csv(c) for c in sorted(Path(root).rglob("*.csv"))]
    tables = [t for t in tables if {"isic_id", "image_type", "lesion_id"} <= set(t.columns)]
    if not tables:
        raise SystemExit(f"MILK10k metadata (isic_id, image_type, lesion_id) not found under {root}")
    meta = max(tables, key=lambda t: (sum(c.startswith("diagnosis") for c in t.columns), len(t)))
    files = {p.stem: p for p in _images(root)}
    diagnosis = [c for c in meta.columns if c.startswith("diagnosis_")]
    items = []
    for row in meta.to_dict("records"):
        path = files.get(str(row["isic_id"]))
        kind = str(row["image_type"]).lower()
        if path is None or not ("clinical" in kind or "dermoscop" in kind):
            continue
        group = f"milk:{row['lesion_id']}"
        source = "milk_clinical" if "clinical" in kind else "milk_dermoscopy"
        items.append(Item(str(path), 1, source, group))
        nevus = any("nevus" in str(row.get(c, "")).lower() for c in diagnosis)
        if source == "milk_clinical" and nevus:
            items += [Item(str(path), 0, "skin_patch", group, box=b) for b in _corner_boxes()[::3]]  # two corners
    return items


def collect_hands(root, n_whole: int, n_patches: int, seed: int) -> list[Item]:
    import pandas as pd
    csvs = sorted(Path(root).rglob("HandInfo*.csv"))
    if not csvs:
        raise SystemExit(f"HandInfo.csv not found under {root}")
    info = pd.read_csv(csvs[0])
    if "irregularities" in info:
        info = info[info["irregularities"] == 0]  # healthy hands only
    files = {p.name: p for p in _images(root)}
    rows = [(str(files[n]), f"hand:{i}") for n, i in zip(info["imageName"], info["id"]) if n in files]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    items = [Item(rows[i][0], 0, "hand", rows[i][1]) for i in order[:n_whole]]
    items += [Item(rows[i][0], 0, "hand_patch", rows[i][1], patch_seed=int(seed * 100003 + k))
              for k, i in enumerate(rng.permutation(len(rows))[:n_patches])]
    return items


def collect_faces(source, n_whole: int, n_patches: int, seed: int) -> list[Item]:
    """FairFace parquet file(s) (column "image" with encoded bytes), or a folder of face photos."""
    path = Path(source)
    if path.is_file() and path.suffix == ".parquet":
        import pandas as pd
        images = [bytes(v["bytes"]) for v in pd.read_parquet(path, columns=["image"])["image"]]
    else:
        images = [str(p) for p in _images(path)]
    if not images:
        raise SystemExit(f"no face images in {source}")
    rng = np.random.default_rng(seed)
    items = [Item(images[i], 0, "face", f"face:{i}") for i in rng.permutation(len(images))[:n_whole]]
    for i in rng.permutation(len(images))[:n_patches]:
        side = float(rng.uniform(0.2, 0.4))  # cheeks, forehead, nose, chin: the central part of a face crop
        x0, y0 = float(rng.uniform(0.25, 0.75 - side)), float(rng.uniform(0.25, 0.8 - side))
        items.append(Item(images[i], 0, "face_patch", f"face:{i}", box=(x0, y0, x0 + side, y0 + side)))
    return items


def collect_folder(root, source: str, limit: int, seed: int, test_only: bool = False) -> list[Item]:
    files = _images(root)
    if not files:
        raise SystemExit(f"no images found under {root}")
    if limit and len(files) > limit:
        files = [files[i] for i in sorted(np.random.default_rng(seed).permutation(len(files))[:limit])]
    return [Item(str(p), 0, source, f"{source}:{p.name}", split="test" if test_only else "") for p in files]


def assign_splits(items: list[Item], seed: int = 42, val: float = 0.1, test: float = 0.2) -> None:
    """70/10/20 by group; all items of one patient / lesion / person (including patches) land in the same part."""
    groups = sorted({it.group for it in items if not it.split})
    order = np.random.default_rng(seed).permutation(len(groups))
    n_test, n_val = round(len(groups) * test), round(len(groups) * val)
    part = {}
    for rank, i in enumerate(order):
        part[groups[i]] = "test" if rank < n_test else ("val" if rank < n_test + n_val else "train")
    for it in items:
        if not it.split:
            it.split = part[it.group]


def build_cache(items: list[Item], path: Path, workers: int) -> tuple[np.ndarray, list[Item]]:
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(items), SIZE, SIZE, 3))
    kept = []
    pool = mp.Pool(workers) if workers > 1 else None
    results = pool.imap(_load_or_none, items, chunksize=32) if pool else map(_load_or_none, items)
    t0 = time.time()
    for i, (item, img) in enumerate(zip(items, results)):
        if img is not None:
            arr[len(kept)] = img
            kept.append(item)
        if (i + 1) % 5000 == 0:
            print(f"  prepared {i + 1}/{len(items)} images ({time.time() - t0:.0f} s)", flush=True)
    if pool:
        pool.close()
        pool.join()
    arr.flush()
    return arr, kept


# ------------------------------------------------------------------------------------------- model
class GateNet(nn.Module):
    """MobileNetV3-Small with one output (logit of "lesion photo"). Takes images in [0, 1]."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.pool = m.features, m.avgpool
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        self.classifier = m.classifier
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        h = self.pool(self.features((x - self.mean) / self.std)).flatten(1)
        return self.classifier(h).squeeze(1)


class MobileGate(nn.Module):
    """uint8 NHWC pixels (the classifier's input) -> probability of "lesion photo"."""

    def __init__(self, net: GateNet):
        super().__init__()
        self.net = net

    def forward(self, pixels):
        x = pixels.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(INPUT, INPUT), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.net(x)).unsqueeze(1)


def quality_jitter(x: torch.Tensor) -> torch.Tensor:
    """Blur, low resolution, noise and JPEG for any image, so that image quality never tells the class."""
    B, dev = x.shape[0], x.device
    pick = lambda p: torch.rand(B, device=dev) < p  # noqa: E731
    v = lambda m: m.view(B, 1, 1, 1)  # noqa: E731
    sel = pick(0.2)
    if sel.any():
        x = torch.where(v(sel), _gaussian_blur(x, torch.rand(B, device=dev) * 1.6 + 0.4, ksize=11), x)
    sel = pick(0.25)
    if sel.any():
        low = F.interpolate(x, scale_factor=float(torch.empty(1).uniform_(0.35, 0.7)), mode="bilinear",
                            antialias=True, align_corners=False)
        x = torch.where(v(sel), F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False), x)
    sel = pick(0.2)
    if sel.any():
        x = torch.where(v(sel), (x + 0.03 * torch.randn_like(x)).clamp(0, 1), x)
    sel = pick(0.2)
    if sel.any() and x.shape[-1] % 8 == 0:
        x = torch.where(v(sel), jpeg_approx(x, torch.rand(B, device=dev) * 60 + 30), x)
    return x


def sample_weights(items: list[Item]) -> torch.Tensor:
    """Every source gets its share of SAMPLING, whatever its size."""
    count = {}
    for it in items:
        count[it.source] = count.get(it.source, 0) + 1
    present = {s: SAMPLING.get(s, 0.0) for s in count}
    half = {lab: sum(p for s, p in present.items() if (s in LESION_SOURCES) == lab) for lab in (True, False)}
    return torch.tensor([0.5 * present[it.source] / half[it.source in LESION_SOURCES] / count[it.source]
                         for it in items], dtype=torch.double)


def train_gate(arr, items, *, epochs: int, batch_size: int, lr: float, samples_per_epoch: int, pretrained: bool,
               seed: int, device) -> GateNet:
    torch.manual_seed(seed)
    net = GateNet(pretrained).to(device)
    train_idx = np.array([i for i, it in enumerate(items) if it.split == "train"])
    labels = np.array([it.label for it in items], dtype=np.float32)
    weights = sample_weights([items[i] for i in train_idx])
    n = samples_per_epoch or len(train_idx)
    steps = max(1, n // batch_size)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    augment = GPUAugment(INPUT, "standard", pad="reflection")
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        net.train()
        order = train_idx[torch.multinomial(weights, steps * batch_size, replacement=True, generator=gen).numpy()]
        total, right, t0 = 0.0, 0.0, time.time()
        for s in range(steps):
            rows = np.sort(order[s * batch_size:(s + 1) * batch_size])
            x = augment(torch.from_numpy(np.array(arr[rows])).to(device))
            x = quality_jitter(x)
            y = torch.from_numpy(labels[rows]).to(device)
            with torch.autocast(device.type, enabled=amp):
                logit = net(x)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            right += ((logit > 0).float() == y).float().mean().item()
        print(f"  epoch {epoch + 1}/{epochs}: loss {total / steps:.4f}, accuracy on training batches "
              f"{right / steps:.4f} ({time.time() - t0:.0f} s)", flush=True)
    return net.eval()


@torch.no_grad()
def predict(net: GateNet, arr, rows: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    """Probabilities with exactly the preprocessing of the exported graph."""
    model = MobileGate(net).to(device).eval()
    out = []
    for s in range(0, len(rows), batch_size):
        x = torch.from_numpy(np.array(arr[rows[s:s + batch_size]])).to(device)
        out.append(model(x).float().cpu().numpy()[:, 0])
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


# ------------------------------------------------------------------------------------------- threshold and rates
def choose_threshold(probs_by_source: dict, target: float = TARGET_ACCEPT, cap: float = MAX_THRESHOLD) -> float:
    """The highest threshold that still accepts at least ``target`` of every lesion source (never above ``cap``)."""
    thresholds = []
    for p in probs_by_source.values():
        p = np.sort(np.asarray(p, dtype=np.float64))
        allowed_misses = int(math.floor(len(p) * (1 - target) + 1e-9))
        thresholds.append(p[allowed_misses])
    return float(min(min(thresholds), cap))


def rates(items, probs: np.ndarray, rows: np.ndarray, threshold: float) -> dict:
    """Per source: number of images and the share accepted (p >= threshold)."""
    out = {}
    for source in sorted({items[i].source for i in rows}):
        mask = np.array([items[i].source == source for i in rows])
        out[source] = {"n": int(mask.sum()), "accepted": float((probs[mask] >= threshold).mean())}
    return out


def summarise(test: dict) -> dict:
    def share(sources, rejected):
        n = sum(test[s]["n"] for s in sources if s in test)
        acc = sum(test[s]["accepted"] * test[s]["n"] for s in sources if s in test)
        return None if not n else float(1 - acc / n if rejected else acc / n)

    return {"lesion_accepted": share(LESION_SOURCES, False), "healthy_skin_rejected": share(HEALTHY_SKIN_SOURCES, True),
            "objects_rejected": share(("object",), True), "unseen_rejected": share(UNSEEN_SOURCES, True)}


# ------------------------------------------------------------------------------------------- export
def parity_image(size: int = SIZE) -> np.ndarray:
    """A deterministic test picture (textured "lesion" on "skin") for the app's self-check."""
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    img = np.stack([205 - 30 * xx, 150 - 20 * yy, 130 - 10 * xx * yy], -1)
    lesion = np.sqrt(((xx - 0.55) / 0.22) ** 2 + ((yy - 0.47) / 0.17) ** 2) < 1
    img[lesion] = np.array([110, 70, 55]) + 25 * np.sin(40 * (xx + yy))[lesion][:, None]
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def export_gate(net: GateNet, out_dir: Path, threshold: float, info: dict) -> dict:
    import onnxruntime as ort
    out_dir.mkdir(parents=True, exist_ok=True)
    module = MobileGate(net.cpu()).eval()
    draft = out_dir / "unchecked_gate.onnx"
    dummy = torch.zeros(1, SIZE, SIZE, 3, dtype=torch.uint8)
    kwargs = dict(input_names=["pixels"], output_names=["lesion_probability"], opset_version=17)
    try:
        try:
            torch.onnx.export(module, (dummy,), str(draft), dynamo=False, **kwargs)
        except TypeError:  # older torch without the dynamo argument
            torch.onnx.export(module, (dummy,), str(draft), **kwargs)
        session = ort.InferenceSession(str(draft), providers=["CPUExecutionProvider"])
        picture = parity_image()
        noise = np.random.default_rng(0).integers(0, 256, picture.shape, dtype=np.uint8)
        for name, image, limit in (("picture", picture, 1e-3), ("mirrored", picture[:, ::-1].copy(), 1e-3),
                                   ("darker", (picture * 0.6).astype(np.uint8), 1e-3), ("noise", noise, 1e-2)):
            with torch.no_grad():
                expected = module(torch.from_numpy(image[None])).numpy()
            got = session.run(["lesion_probability"], {"pixels": image[None]})[0]
            diff = float(np.abs(got - expected).max())
            print(f"  export check, {name}: ONNX vs PyTorch {diff:.1e} | {'ok' if diff <= limit else 'FAILED'}")
            if not diff <= limit:
                raise SystemExit("export check failed; no gate model was written")
        probability = float(session.run(["lesion_probability"], {"pixels": picture[None]})[0][0, 0])
        draft.replace(out_dir / "gate.onnx")
    finally:
        draft.unlink(missing_ok=True)
    sha = hashlib.sha256((out_dir / "gate.onnx").read_bytes()).hexdigest()
    info = {**info, "threshold": threshold, "onnx_sha256": sha, "exported": datetime.date.today().isoformat(),
            "input": {"name": "pixels", "type": "uint8", "shape": [1, SIZE, SIZE, 3]},
            "output": {"name": "lesion_probability", "meaning": "accept the photo if >= threshold"}}
    (out_dir / "gate_info.json").write_text(json.dumps(info, indent=2))
    (out_dir / "gate_parity.json").write_text(json.dumps(
        {"onnx_sha256": sha, "pixels_base64": base64.b64encode(picture.tobytes()).decode(), "probability": probability}))
    return info


def preflight(pretrained: bool = True) -> None:
    """Export an untrained gate once. The notebook calls this first, so that an environment that cannot write the
    app's model fails before the data download and the training, not after them."""
    with tempfile.TemporaryDirectory() as tmp:
        export_gate(GateNet(pretrained), Path(tmp), MAX_THRESHOLD, {})
    print("this environment can train and export the gate")


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pad", "milk", "hands", "faces", "coco", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--imagenette", default=None, help="test-only pictures (e.g. imagenette2-160/val)")
    ap.add_argument("--flowers", default=None, help="test-only pictures")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--samples_per_epoch", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hands_whole", type=int, default=3000)
    ap.add_argument("--hand_patches", type=int, default=4000)
    ap.add_argument("--faces_whole", type=int, default=3000)
    ap.add_argument("--face_patches", type=int, default=4000)
    ap.add_argument("--coco_limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--no_pretrained", action="store_true", help="offline tests only")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = (collect_pad(args.pad) + collect_milk(args.milk)
             + collect_hands(args.hands, args.hands_whole, args.hand_patches, args.seed)
             + collect_faces(args.faces, args.faces_whole, args.face_patches, args.seed)
             + collect_folder(args.coco, "object", args.coco_limit, args.seed))
    for source, root in (("imagenette", args.imagenette), ("flowers", args.flowers)):
        if root:
            items += collect_folder(root, source, 0, args.seed, test_only=True)
    assign_splits(items, seed=42)
    print(f"{len(items)} images; preparing them once at {SIZE} px")
    arr, items = build_cache(items, out / "gate_cache.npy", args.workers)
    counts = {}
    for it in items:
        counts.setdefault(it.source, {"train": 0, "val": 0, "test": 0})[it.split] += 1
    print(json.dumps(counts, indent=1))

    net = train_gate(arr, items, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                     samples_per_epoch=args.samples_per_epoch, pretrained=not args.no_pretrained, seed=args.seed,
                     device=device)
    val = np.array([i for i, it in enumerate(items) if it.split == "val"])
    test = np.array([i for i, it in enumerate(items) if it.split == "test"])
    p_val, p_test = predict(net, arr, val, device), predict(net, arr, test, device)
    lesion_val = {s: p_val[[items[i].source == s for i in val]] for s in LESION_SOURCES}
    threshold = choose_threshold({s: p for s, p in lesion_val.items() if len(p)})
    report = {"threshold": threshold, "validation": rates(items, p_val, val, threshold),
              "test": rates(items, p_test, test, threshold), "counts": counts}
    report["summary"] = summarise(report["test"])
    (out / "gate_report.json").write_text(json.dumps(report, indent=2))

    print(f"\nthreshold {threshold:.4f} (accepts at least {100 * TARGET_ACCEPT:.0f}% of validation lesion photos)")
    print("test part, share ACCEPTED as a lesion photo:")
    for source, r in report["test"].items():
        kind = "should be accepted" if source in LESION_SOURCES else "should be rejected"
        print(f"  {source:16s} {100 * r['accepted']:6.1f}%  of {r['n']:5d}  ({kind})")
    s = report["summary"]
    print("summary: lesion photos accepted {:.1%}, healthy skin rejected {:.1%}, objects rejected {:.1%}{}".format(
        s["lesion_accepted"], s["healthy_skin_rejected"], s["objects_rejected"],
        "" if s["unseen_rejected"] is None else f", never-seen picture kinds rejected {s['unseen_rejected']:.1%}"))

    info = export_gate(net, out, threshold, {"arch": "mobilenet_v3_small", "pretrained": not args.no_pretrained,
                                             "summary": s, "test": report["test"], "target_accept": TARGET_ACCEPT,
                                             "epochs": args.epochs, "seed": args.seed})
    print(f"gate model written to {out} (sha256 {info['onnx_sha256'][:16]})")


if __name__ == "__main__":
    main()
