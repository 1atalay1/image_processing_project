"""Reject photos that are not skin lesions, without retraining: the energy score of the model's logits.

A softmax classifier always spreads 100% over its six classes, so a photo of a cup or a flower can still get a 90% "top
class". The energy score keeps what the softmax throws away, the size of the logits:

    score(x) = T * logsumexp(logits / T)          (= -E(x), the negative free energy; Liu et al., NeurIPS 2020)

Photos like the training lesions produce large logits and a high score; unrelated photos a lower one. A photo is
accepted when ``score >= threshold``. The threshold is chosen on real lesion photos so that ``target_tpr`` (95%) of them
are accepted; how many unrelated photos it rejects is then measured, not assumed. The max-softmax probability (MSP) is
available as ``--score msp`` for comparison.

    # once for a model exported before this module existed: expose the logits (weights are not touched)
    python -m domainshift.ood add-logits --model_dir mobile/assets/model

    # choose the threshold on lesion photos, measure it on held-out lesion photos and on unrelated photos,
    # and write it into model_info.json ("ood" block), which the app reads
    python -m domainshift.ood calibrate --model_dir mobile/assets/model --id path/to/lesion_photos \
        --ood path/to/flowers path/to/objects --write

``--id`` and ``--ood`` take folders (searched recursively for .jpg/.jpeg/.png) or .txt files with one path per line.
Photos are prepared exactly like the training cache and the app (``prepare._load_resize``: EXIF, centre square, bicubic
resize to the model's input size).
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

SCORES = ("energy", "msp")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


# --------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------
def _logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def energy_score(logits, temperature: float = 1.0) -> np.ndarray:
    """T * logsumexp(logits / T) per row, i.e. the negative energy. Higher = more like the training photos."""
    z = np.asarray(logits, dtype=np.float64)
    return temperature * _logsumexp(z / temperature, axis=-1)


def msp_score(logits) -> np.ndarray:
    """Largest softmax probability per row."""
    z = np.asarray(logits, dtype=np.float64)
    return np.exp(np.max(z, axis=-1) - _logsumexp(z, axis=-1))


def ood_score(logits, score: str = "energy", temperature: float = 1.0) -> np.ndarray:
    if score == "energy":
        return energy_score(logits, temperature)
    if score == "msp":
        return msp_score(logits)
    raise ValueError(f"unknown score '{score}', expected one of {SCORES}")


def calibrate_threshold(id_scores, target_tpr: float = 0.95) -> float:
    """Largest threshold that still accepts at least ``target_tpr`` of ``id_scores`` (accept: score >= threshold)."""
    s = np.sort(np.asarray(id_scores, dtype=np.float64))
    if s.size == 0 or not 0 < target_tpr <= 1:
        raise ValueError("need at least one score and 0 < target_tpr <= 1")
    k = int(np.floor((1 - target_tpr) * s.size + 1e-9))
    return float(s[min(k, s.size - 1)])


def auroc(id_scores, ood_scores) -> float:
    """Probability that a random lesion photo scores higher than a random unrelated photo (ties count half)."""
    a, b = np.asarray(id_scores, np.float64), np.asarray(ood_scores, np.float64)
    if a.size == 0 or b.size == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):  # average ranks of ties
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:a.size].sum() - a.size * (a.size + 1) / 2) / (a.size * b.size))


def accepted(scores, threshold: float) -> np.ndarray:
    return np.asarray(scores) >= threshold


# --------------------------------------------------------------------------------------
# Images and the ONNX model
# --------------------------------------------------------------------------------------
def list_images(sources) -> list[Path]:
    out = []
    for src in sources:
        p = Path(src)
        if p.suffix.lower() == ".txt":
            out += [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
        elif p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_SUFFIXES and q.is_file())
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(src)
    return out


def load_pixels(paths, size: int) -> tuple[np.ndarray, list[Path]]:
    """uint8 (N,S,S,3) prepared like the training cache; unreadable files are skipped."""
    from .prepare import _load_resize
    imgs, ok = [], []
    for p in paths:
        a = _load_resize((str(p), size))
        if a is not None:
            imgs.append(a)
            ok.append(Path(p))
    return (np.stack(imgs) if imgs else np.zeros((0, size, size, 3), np.uint8)), ok


def onnx_logits(model_path: Path, pixels: np.ndarray) -> np.ndarray:
    """Logits (N,K) of the exported model, one image at a time (the graph has a fixed batch of 1)."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    if "logits" not in {o.name for o in session.get_outputs()}:
        raise SystemExit(f"{model_path} has no 'logits' output; run `python -m domainshift.ood add-logits` first")
    rows = [session.run(["logits"], {"pixels": px[None]})[0][0] for px in pixels]
    return np.stack(rows) if rows else np.zeros((0, 0), np.float32)


def add_logits_output(src: Path, dst: Path) -> None:
    """Copy of the ONNX model with the input of its final Softmax ("probabilities") as an extra output "logits".

    Nothing is recomputed or retrained: the graph gets one Identity node and one output, the weights stay byte-identical.
    """
    import onnx
    from onnx import TensorProto, helper
    model = onnx.load(str(src))
    graph = model.graph
    names = [o.name for o in graph.output]
    if "logits" in names:
        onnx.save(model, str(dst))
        return
    softmax = [n for n in graph.node if n.op_type == "Softmax" and "probabilities" in n.output]
    if len(softmax) != 1:
        raise SystemExit("could not find the Softmax that produces 'probabilities'")
    if softmax[0].input[0] != "logits":  # the tensor may already be called "logits", just not be an output
        graph.node.append(helper.make_node("Identity", [softmax[0].input[0]], ["logits"], name="logits_output"))
    probs = next(o for o in graph.output if o.name == "probabilities")
    shape = [d.dim_value for d in probs.type.tensor_type.shape.dim]
    graph.output.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, shape))
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def add_logits_to_bundle(model_dir: Path) -> dict:
    """Adds the 'logits' output to an exported bundle and updates model_info.json and parity.json to the new file.

    Accepted only if the new file reproduces the old probabilities and CAM exactly and softmax(logits) equals them.
    """
    from .export import MODEL_FILE, check_inputs, run_onnx
    model_dir = Path(model_dir)
    path = model_dir / MODEL_FILE
    info = json.loads((model_dir / "model_info.json").read_text())
    parity = json.loads((model_dir / "parity.json").read_text())
    size = int(info["input"]["shape"][1])
    draft = model_dir / f"unchecked_{MODEL_FILE}"
    try:
        add_logits_output(path, draft)
        worst = 0.0
        inputs = [*check_inputs(size), ("parity", "picture", np.frombuffer(base64.b64decode(parity["pixels_base64"]),
                                                                           np.uint8).reshape(size, size, 3))]
        for name, _, img in inputs:
            old_p, old_c = run_onnx(path, img[None])
            new_p, new_c, logits = run_onnx(draft, img[None], ("probabilities", "cam", "logits"))
            if not (np.array_equal(old_p, new_p) and np.array_equal(old_c, new_c)):
                raise SystemExit(f"adding the logits output changed the model's outputs ({name}); nothing was replaced")
            worst = max(worst, float(np.abs(_softmax(logits.astype(np.float64)) - new_p).max()))
        if worst > 1e-5:
            raise SystemExit(f"softmax(logits) differs from the probabilities by {worst:.1e}; nothing was replaced")
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    pixels = np.frombuffer(base64.b64decode(parity["pixels_base64"]), np.uint8).reshape(1, size, size, 3)
    (logits,) = run_onnx(path, pixels, ("logits",))
    info["onnx_sha256"] = parity["onnx_sha256"] = sha
    info.setdefault("export_checks", {})["logits_output_added"] = {
        "date": datetime.date.today().isoformat(),
        "note": "'logits' output added after export (Identity on the Softmax input); weights unchanged, probabilities "
                "and CAM bit-identical to the previous file",
        "max_abs_diff_softmax_of_logits_vs_probabilities": worst}
    parity["logits"] = [float(v) for v in logits[0]]
    (model_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    (model_dir / "parity.json").write_text(json.dumps(parity))
    print(f"added 'logits' to {path} | softmax(logits) vs probabilities {worst:.1e} | sha256 {sha[:16]}…")
    return info


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
def summarize(id_cal, id_holdout, ood_sets: dict, threshold: float, score: str) -> dict:
    """Acceptance rates for the threshold: calibration and held-out lesions, every unrelated set, AUROC."""
    rows = {}
    for name, s in ood_sets.items():
        rows[name] = {"n": int(len(s)), "accepted": float(accepted(s, threshold).mean()) if len(s) else None}
    all_ood = np.concatenate(list(ood_sets.values())) if ood_sets else np.zeros(0)
    id_all = np.concatenate([id_cal, id_holdout])
    return {"score": score, "threshold": threshold,
            "tpr_calibration": float(accepted(id_cal, threshold).mean()),
            "tpr_holdout": float(accepted(id_holdout, threshold).mean()) if len(id_holdout) else None,
            "ood": rows,
            "ood_rejected_total": float(1 - accepted(all_ood, threshold).mean()) if len(all_ood) else None,
            "auroc": auroc(id_all, all_ood)}


def calibrate(model_dir: Path, id_sources, ood_sources=(), *, score: str = "energy", temperature: float = 1.0,
              target_tpr: float = 0.95, holdout: float = 0.5, seed: int = 0, id_name: str | None = None,
              write: bool = False, cache: Path | None = None) -> dict:
    from .export import MODEL_FILE
    model_dir = Path(model_dir)
    info = json.loads((model_dir / "model_info.json").read_text())
    size = int(info["input"]["shape"][1])
    model_path = model_dir / MODEL_FILE

    def logits_of(sources) -> np.ndarray:
        paths = list_images(sources)
        pixels, ok = load_pixels(paths, size)
        print(f"  {len(ok)} of {len(paths)} photos read from {', '.join(map(str, sources))}")
        return onnx_logits(model_path, pixels)

    cached = dict(np.load(cache)) if cache and Path(cache).exists() else {}
    id_logits = cached["id"] if "id" in cached else logits_of(id_sources)
    ood_logits = {}
    for src in ood_sources:
        key = f"ood:{Path(src).name}"
        ood_logits[Path(src).name] = cached[key] if key in cached else logits_of([src])
    if cache:
        np.savez_compressed(cache, id=id_logits, **{f"ood:{k}": v for k, v in ood_logits.items()})

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(id_logits))
    n_hold = int(round(holdout * len(perm)))
    hold, cal = perm[:n_hold], perm[n_hold:]

    results = {}
    for name in SCORES:  # both are reported; ``score`` decides what the app uses
        t = temperature if name == "energy" else 1.0
        s_id = ood_score(id_logits, name, t)
        thr = calibrate_threshold(s_id[cal], target_tpr)
        results[name] = summarize(s_id[cal], s_id[hold], {k: ood_score(v, name, t) for k, v in ood_logits.items()},
                                  thr, name)
    chosen = results[score]
    block = {"score": score, "temperature": temperature if score == "energy" else 1.0,
             "threshold": chosen["threshold"], "target_tpr": target_tpr, "onnx_sha256": info["onnx_sha256"],
             "calibrated": datetime.date.today().isoformat(),
             "calibration": {"id_images": id_name or ", ".join(map(str, id_sources)), "n_calibration": int(len(cal)),
                             "n_holdout": int(len(hold)), "seed": seed, **{k: v for k, v in results.items()}}}
    for name, r in results.items():
        ood_txt = ", ".join(f"{k} {100 * (1 - v['accepted']):.0f}% rejected" for k, v in r["ood"].items())
        print(f"  {name:6s} threshold {r['threshold']:.4g} | lesions accepted: calibration "
              f"{100 * r['tpr_calibration']:.1f}%, held out {100 * (r['tpr_holdout'] or 0):.1f}% | {ood_txt} | "
              f"AUROC {r['auroc']:.3f}")
    if write:
        info["ood"] = block
        (model_dir / "model_info.json").write_text(json.dumps(info, indent=2))
        print(f"wrote the '{score}' threshold into {model_dir / 'model_info.json'}")
    return block


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add-logits", help="expose the logits of an already exported model")
    a.add_argument("--model_dir", required=True)
    c = sub.add_parser("calibrate", help="choose and measure the rejection threshold")
    c.add_argument("--model_dir", required=True)
    c.add_argument("--id", nargs="+", required=True, help="lesion photos (folders or .txt lists)")
    c.add_argument("--id_name", default=None, help="description of the lesion photos for the model card")
    c.add_argument("--ood", nargs="*", default=[], help="unrelated photos, one folder per set (only measured)")
    c.add_argument("--score", choices=SCORES, default="energy")
    c.add_argument("--temperature", type=float, default=1.0)
    c.add_argument("--target_tpr", type=float, default=0.95)
    c.add_argument("--holdout", type=float, default=0.5, help="share of lesion photos kept out of the calibration")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--cache", default=None, help=".npz to keep the logits between runs")
    c.add_argument("--write", action="store_true", help="store the threshold in model_info.json")
    args = ap.parse_args(argv)
    if args.cmd == "add-logits":
        add_logits_to_bundle(Path(args.model_dir))
    else:
        calibrate(Path(args.model_dir), args.id, args.ood, score=args.score, temperature=args.temperature,
                  target_tpr=args.target_tpr, holdout=args.holdout, seed=args.seed, id_name=args.id_name,
                  write=args.write, cache=Path(args.cache) if args.cache else None)


if __name__ == "__main__":
    main()
