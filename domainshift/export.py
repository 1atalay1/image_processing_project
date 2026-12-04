"""Export a trained checkpoint to a single ONNX file for the Android app.

    python -m domainshift.export --ckpt runs/deploy/model/model.pt --runs_dir runs --out_dir runs/deploy/mobile_model
    python -m domainshift.export --placeholder --out_dir mobile/assets/model     # random weights, to try the app

Writes into --out_dir
    skin_lesion.onnx   input  "pixels"        uint8 [1,S,S,3] RGB, S = training cache size (256): the centre square
                                               of the photo, resized like the training cache (prepare.py)
                       output "probabilities" float [1,6]       softmax, class order of model_info.json
                       output "cam"           float [1,6,7,7]   class activation maps; for this architecture
                                                                (global average pool + linear) they equal Grad-CAM
                       output "logits"        float [1,6]       scores before the softmax; the app computes the energy
                                                                score from them to reject photos that are not lesions
    model_info.json    classes, preprocessing, recipe and its cross-validated PAD-UFES-20 performance
    parity.json        a test input and the outputs the app must reproduce on the phone

A new model needs a new threshold for rejecting non-lesion photos: run ``python -m domainshift.ood calibrate`` after the
export (see domainshift/ood.py); until then the model card has no "ood" block and the app shows every result.

The graph resizes 256 -> 224 and normalizes internally exactly like the evaluation code. Before anything is accepted,
ONNX Runtime outputs are compared with PyTorch, and PyTorch's wrapper with the evaluation path of ``engine.predict``;
a model that fails the check never gets the final file name, so the previous files stay as they were.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import GPUAugment
from .labels import CLASSES, NUM_CLASSES
from .models import Classifier, load_checkpoint

MODEL_FILE = "skin_lesion.onnx"
CACHE_SIZE = 256  # side of the training cache (prepare.py --cache_size)
# Allowed differences (probabilities: absolute; CAM: relative to its maximum). "probabilities" and "cam" compare ONNX
# Runtime with PyTorch; "wrapper" compares the PyTorch wrapper with the evaluation code path. Pictures like the ones the
# app sees get the strict limits. Pure noise is a stress input far from any photo, where float32 rounding alone can move
# the outputs much more, so it only has to catch real errors, which are far larger. Measured on trained models: switching
# ONNX Runtime's graph optimisation off moved the CAM of noise by 9e-4; the correct wrapper differed from the evaluation
# path by 1.2e-4 on noise and 8e-7 on pictures, while real preprocessing mistakes (alignment, antialiasing, interpolation,
# no resize, channel order) differed by 7e-4 or more on every picture and 2e-2 or more on noise.
# "logits" is relative to max(1, largest logit), like the CAM.
TOLERANCE = {"picture": {"probabilities": 1e-3, "cam": 1e-3, "logits": 1e-3, "wrapper": 1e-4},
             "noise": {"probabilities": 1e-2, "cam": 5e-2, "logits": 5e-2, "wrapper": 5e-3}}
OUTPUTS = ("probabilities", "cam", "logits")
CLASS_NAMES = {"AK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "MEL": "Melanoma",
               "NV": "Melanocytic nevus (mole)", "SCC": "Squamous cell carcinoma", "BKL": "Benign keratosis-like lesion"}
MALIGNANCY = {"AK": "pre-cancerous", "BCC": "cancer", "MEL": "cancer", "NV": "benign", "SCC": "cancer", "BKL": "benign"}


class MobileModel(nn.Module):
    """uint8 NHWC pixels -> (class probabilities, class activation maps, logits)."""

    def __init__(self, model: Classifier, img_size: int):
        super().__init__()
        self.model = model
        self.img_size = img_size

    def forward(self, pixels: torch.Tensor):
        x = pixels.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        fmap = self.model.feature_map(x)
        logits = self.model.head(fmap)
        probs = torch.softmax(logits, dim=1)
        cam = F.relu(torch.einsum("kc,bchw->bkhw", self.model.fc.weight, fmap))
        return probs, cam, logits


def parity_image(size: int = CACHE_SIZE) -> np.ndarray:
    """A deterministic, structured test picture (a textured 'lesion' on 'skin')."""
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    img = np.stack([205 - 30 * xx, 150 - 20 * yy, 130 - 10 * xx * yy], -1)
    lesion = np.sqrt(((xx - 0.55) / 0.22) ** 2 + ((yy - 0.47) / 0.17) ** 2) < 1
    img[lesion] = np.array([110, 70, 55]) + 25 * np.sin(40 * (xx + yy))[lesion][:, None]
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def export_onnx(module: nn.Module, path: Path, cache_size: int = CACHE_SIZE) -> None:
    dummy = torch.zeros(1, cache_size, cache_size, 3, dtype=torch.uint8)
    kwargs = dict(input_names=["pixels"], output_names=list(OUTPUTS), opset_version=17)
    try:  # TorchScript-based exporter: one self-contained file
        torch.onnx.export(module, (dummy,), str(path), dynamo=False, **kwargs)
    except Exception as exc:  # noqa: BLE001 - newer torch versions: fall back to the dynamo exporter
        print(f"  TorchScript exporter unavailable ({type(exc).__name__}); using the dynamo exporter")
        torch.onnx.export(module, (dummy,), str(path), dynamo=True, external_data=False, **kwargs)


def run_onnx(path: Path, pixels: np.ndarray, outputs=("probabilities", "cam")):
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(list(outputs), {"pixels": pixels})


def check_inputs(size: int = CACHE_SIZE) -> list[tuple[str, str, np.ndarray]]:
    """(name, kind, image) of every input of the export check."""
    picture = parity_image(size)
    noise = np.random.default_rng(0).integers(0, 256, picture.shape, dtype=np.uint8)
    return [("test picture", "picture", picture), ("mirrored picture", "picture", picture[:, ::-1].copy()),
            ("darker picture", "picture", (picture * 0.6).astype(np.uint8)), ("noise", "noise", noise)]


def within_tolerance(kind: str, diff: dict) -> bool:
    return all(diff[key] <= limit for key, limit in TOLERANCE[kind].items() if key in diff)  # NaN fails as well


def verify(module: MobileModel, path: Path, inputs: list[tuple[str, str, np.ndarray]]) -> dict:
    """ONNX Runtime must match PyTorch, and the wrapper must match the evaluation code path. Prints every difference."""
    prep = GPUAugment(module.img_size, "eval")
    rows, failed = [], []
    for name, kind, img in inputs:
        x = torch.from_numpy(img[None])
        with torch.no_grad():
            probs, cam, logits = module(x)
            reference = torch.softmax(module.model(prep(x)), 1)
        o_probs, o_cam = run_onnx(path, img[None])
        (o_logits,) = run_onnx(path, img[None], ("logits",))
        scale = max(1.0, float(cam.abs().max()))
        diff = {"probabilities": float(np.abs(o_probs - probs.numpy()).max()),
                "cam": float(np.abs(o_cam - cam.numpy()).max()) / scale,
                "logits": float(np.abs(o_logits - logits.numpy()).max()) / max(1.0, float(logits.abs().max())),
                "wrapper": float((probs - reference).abs().max())}
        ok = within_tolerance(kind, diff)
        print(f"  export check, {name}: ONNX vs PyTorch probabilities {diff['probabilities']:.1e}, CAM "
              f"{diff['cam']:.1e}, logits {diff['logits']:.1e} | wrapper vs evaluation {diff['wrapper']:.1e} | {'ok' if ok else 'FAILED'}")
        rows.append({"input": name, "kind": kind, **diff})
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit(f"export check failed for: {', '.join(failed)} (differences above); no model file was replaced")
    return {"max_abs_diff_onnx_vs_pytorch": max(max(r["probabilities"], r["cam"]) for r in rows if r["kind"] == "picture"),
            "max_abs_diff_wrapper_vs_evaluation": max(r["wrapper"] for r in rows), "inputs": rows}


def recipe_performance(runs_dir: Path, recipe: str) -> dict | None:
    """Cross-validated PAD-UFES-20 performance of the deployed recipe, from the report tables."""
    import pandas as pd
    table, per_class, gap = (runs_dir / "report" / n for n in
                             ("table_methods.csv", "table_per_class_recall.csv", "table_gap_per_class.csv"))
    if not (table.exists() and per_class.exists()):
        return None
    t = pd.read_csv(table).set_index("run")
    if recipe not in t.index:
        return None
    row, rec = t.loc[recipe], pd.read_csv(per_class).set_index("run").loc[recipe]
    n_images = None
    if gap.exists():
        g = pd.read_csv(gap)
        n_images = int(g[g["model"] == g["model"].iloc[0]]["n_cross_domain"].sum())
    return {"description": "patient-level 5-fold cross-validation of this recipe on PAD-UFES-20; the app's model itself "
                           "is trained on all patients, so it has no held-out test set of its own",
            "n_images": n_images, "balanced_accuracy": float(row["ba"]),
            "balanced_accuracy_ci95": [float(row["ba_lo"]), float(row["ba_hi"])], "macro_f1": float(row["f1"]),
            "recall": {c: float(rec[c]) for c in CLASSES}}


def write_bundle(module: MobileModel, out_dir: Path, info: dict, cache_size: int = CACHE_SIZE) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MODEL_FILE
    draft = out_dir / f"unchecked_{MODEL_FILE}"
    try:
        export_onnx(module, draft, cache_size)
        checks = verify(module, draft, check_inputs(cache_size))
        draft.replace(path)  # only a checked model gets the real name; a failed export keeps the previous files
    finally:
        draft.unlink(missing_ok=True)
    test = parity_image(cache_size)
    probs, cam, logits = run_onnx(path, test[None], OUTPUTS)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {**info, "input": {"name": "pixels", "type": "uint8", "shape": [1, cache_size, cache_size, 3],
                              "preprocessing": "apply EXIF orientation, RGB, centre square crop, Pillow-style "
                                               f"antialiased bicubic resize to {cache_size}x{cache_size}"},
            "classes": [{"code": c, "name": CLASS_NAMES[c], "category": MALIGNANCY[c]} for c in CLASSES],
            "onnx_sha256": sha, "exported": datetime.date.today().isoformat(), "export_checks": checks}
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    (out_dir / "parity.json").write_text(json.dumps({
        "onnx_sha256": sha, "pixels_base64": base64.b64encode(test.tobytes()).decode(),
        "probabilities": [float(v) for v in probs[0]], "logits": [float(v) for v in logits[0]],
        "cam_shape": list(cam.shape),
        "cam": [float(v) for v in cam.ravel()]}))
    size = path.stat().st_size / 1e6
    print(f"exported {path} ({size:.1f} MB) | ONNX vs PyTorch max diff {checks['max_abs_diff_onnx_vs_pytorch']:.1e} | "
          f"wrapper vs evaluation max diff {checks['max_abs_diff_wrapper_vs_evaluation']:.1e}")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="model.pt of the deployment run (or of any run)")
    src.add_argument("--placeholder", action="store_true",
                     help="random weights: only to try the app before the real model exists")
    ap.add_argument("--runs_dir", default=None, help="adds the recipe's cross-validated performance to the model card")
    ap.add_argument("--recipe", default=None, help="recipe name (default: read from the deployment run's config.json)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args(argv)

    cache_size = CACHE_SIZE
    if args.placeholder:
        torch.manual_seed(0)
        model = Classifier("efficientnet_b0", NUM_CLASSES, pretrained=False).eval()
        module = MobileModel(model, 224).eval()
        info = {"placeholder": True, "arch": "efficientnet_b0", "recipe": None, "recipe_label": "untrained placeholder",
                "evaluation": None}
    else:
        ckpt = Path(args.ckpt)
        model, cfg = load_checkpoint(ckpt)
        module = MobileModel(model, cfg["img_size"]).eval()
        run_cfg_path = ckpt.parent / "config.json"
        run_cfg = json.loads(run_cfg_path.read_text()) if run_cfg_path.exists() else {}
        cache_size = int(run_cfg.get("cache_size", CACHE_SIZE))  # the app must resize like the training cache
        recipe = args.recipe or re.sub(r"^deploy_", "", run_cfg.get("name", "")) or None
        from .plots import method_label
        evaluation = recipe_performance(Path(args.runs_dir), recipe) if args.runs_dir and recipe else None
        if args.runs_dir and recipe and evaluation is None:
            print(f"  [warn] no report row for '{recipe}': the model card will have no performance numbers")
        info = {"placeholder": False, "arch": cfg["arch"], "recipe": recipe,
                "recipe_label": method_label(recipe) if recipe else ckpt.parent.name,
                "deployment_training_images": run_cfg.get("n_labeled") if run_cfg.get("deploy") else None,
                "protocol": run_cfg.get("protocol"), "evaluation": evaluation}
    write_bundle(module, Path(args.out_dir), info, cache_size)


if __name__ == "__main__":
    main()
