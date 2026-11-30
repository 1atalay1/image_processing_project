"""Run the whole experiment suite. Every step is resumable: finished runs are skipped, so after a Colab disconnect you
simply call the same command again. Runs made by an older protocol (see ``protocol.py``) are moved to
``<runs_dir>/_superseded/`` and trained again. ``--dry_run`` only prints what would be skipped or trained.

    python -m domainshift.pipeline --prep_dir prep --runs_dir runs --seeds 0 --folds 0 1 2 3 4

Stages (``--stages``; always executed in this order; default = all except deploy and export)
    baseline   ISIC-only model, standard augmentation                       -> runs/seed<S>/baseline
    aug        ISIC-only model, smartphone-style augmentation                -> runs/seed<S>/smartphone_aug
    finetune   fine-tune the source models on k labeled PAD images / class   -> runs/seed<S>/ft_<init>_k<k>_fold<F>
    dann       domain-adversarial adaptation with unlabeled PAD images       -> runs/seed<S>/dann_fold<F>
    report     tables + figures                                              -> <runs_dir>/report
    gradcam    Grad-CAM figures and statistics                               -> <runs_dir>/gradcam
    features   feature-space (t-SNE) analysis                                -> <runs_dir>/features
    deploy     model for the mobile app: the chosen fine-tuning recipe on
               labeled images of *all* PAD patients                          -> <runs_dir>/deploy/model
    export     ONNX model, model card and parity check for the mobile app    -> <runs_dir>/deploy/mobile_model
    writeup    written report with the current numbers                       -> <runs_dir>/report/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .protocol import protocol_version, run_version

DEFAULT_STAGES = ["baseline", "aug", "finetune", "dann", "report", "gradcam", "features", "writeup"]
ALL_STAGES = ["baseline", "aug", "finetune", "dann", "report", "gradcam", "features", "deploy", "export", "writeup"]


def run(cmd: list[str], keep_going: bool):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run([str(c) for c in cmd])
    if res.returncode != 0:
        msg = f"command failed with exit code {res.returncode}"
        if keep_going:
            print("WARNING:", msg)
        else:
            raise SystemExit(msg)


def run_state(out: Path, version: int, name: str) -> tuple[str, int | None]:
    """('done' | 'partial' | 'outdated' | 'new', protocol version found in the run directory ``out``)."""
    if (out / "done.json").exists():
        cfg = json.loads((out / "config.json").read_text())
        found = run_version(cfg)
        return ("done" if found >= version and cfg.get("name") == name else "outdated"), found
    if out.exists() and any(out.iterdir()):
        marker = out / "protocol.json"
        found = json.loads(marker.read_text())["protocol"] if marker.exists() else 1
        return ("partial" if found >= version else "outdated"), found
    return "new", None


def archive(out: Path, runs: Path, version: int) -> Path:
    """Move an outdated run aside. Nothing is deleted."""
    parent = runs / "_superseded" / out.parent.relative_to(runs)
    dest, n = parent / f"{out.name}__protocol{version}", 1
    while dest.exists():
        dest, n = parent / f"{out.name}__protocol{version}_{n}", n + 1
    parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(dest))
    return dest


def best_recipe(runs: Path) -> str:
    """Fine-tuning recipe with the best cross-validated PAD-UFES-20 balanced accuracy in the report."""
    import pandas as pd
    table = runs / "report" / "table_methods.csv"
    if not table.exists():
        raise SystemExit(f"{table} not found: run the 'report' stage first (or pass --deploy_run)")
    t = pd.read_csv(table)
    t = t[t["run"].str.startswith("ft_")]
    if t.empty:
        raise SystemExit("the report has no fine-tuned method to deploy")
    return str(t.loc[t["ba"].idxmax(), "run"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--stages", nargs="+", default=DEFAULT_STAGES, choices=ALL_STAGES)
    ap.add_argument("--dry_run", action="store_true", help="only print which runs would be skipped or (re-)trained")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="PAD-UFES-20 test folds (default: all)")
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=None, help="source epochs for baseline / aug / dann (default 15)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--ft_sizes", nargs="+", default=["5", "10", "20", "50", "all"],
                    help="labeled target images per class for fine-tuning ('all' = every labeled image of the pool)")
    ap.add_argument("--ft_inits", nargs="+", default=["baseline", "smartphone_aug"], choices=["baseline", "smartphone_aug"])
    ap.add_argument("--ft_epochs", type=int, default=None)
    ap.add_argument("--ft_lr", type=float, default=None)
    ap.add_argument("--dann_lambda", type=float, default=0.3)
    ap.add_argument("--dann_tag", default="", help="suffix for the DANN run names, e.g. _l0.1 for a lambda sensitivity run")
    ap.add_argument("--dann_variants", nargs="+", default=["dann"], choices=["dann", "dann_smartphone_aug"],
                    help="'dann_smartphone_aug' = DANN whose source images also get the smartphone augmentation")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--keep_going", action="store_true")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--gradcam_ft_size", default="20")
    ap.add_argument("--deploy_run", default=None,
                    help="recipe of the mobile model, e.g. ft_smartphone_aug_k50 (default: best fine-tune run in the report)")
    args = ap.parse_args(argv)

    py = sys.executable
    runs = Path(args.runs_dir)
    from .data import load_meta
    n_folds = load_meta(args.prep_dir)["n_folds"]
    folds = args.folds if args.folds is not None else list(range(n_folds))
    plan: Counter = Counter()

    common = ["--prep_dir", args.prep_dir, "--arch", args.arch, "--img_size", args.img_size,
              "--batch_size", args.batch_size, "--num_workers", args.num_workers]
    if args.no_pretrained:
        common.append("--no_pretrained")
    if args.limit_train:
        common += ["--limit_train", args.limit_train]

    def train(name, out, method, seed, extra=(), subset_size=None, init_name=None):
        out = Path(out)
        version = protocol_version(method, subset_size=subset_size, init_name=init_name)
        state, found = run_state(out, version, name)
        label = f"seed{seed}/{out.name}" if out.parent.name.startswith("seed") else f"{out.parent.name}/{out.name}"
        if state == "done":
            plan["skip"] += 1
            print(f"[skip] {label} (trained with protocol {found})")
            return
        action = {"new": "train", "partial": "resume", "outdated": "re-train"}[state]
        plan[action] += 1
        if args.dry_run:
            why = f" (made with protocol {found}, current {version})" if state == "outdated" else ""
            print(f"[plan] {label}: {action}{why}")
            return
        if state == "outdated":
            print(f"[outdated] {label}: protocol {found} -> {version}; the old run is kept in {archive(out, runs, found)}")
        cmd = [py, "-m", "domainshift.train", "--method", method, "--out_dir", out, "--name", name, "--seed", seed,
               *common, *extra]
        run(cmd, args.keep_going)

    def source_ready(sdir: Path, init: str) -> bool:
        state, _ = run_state(sdir / init, protocol_version(init), init)
        return state == "done"

    src_epochs = ["--epochs", args.epochs] if args.epochs else []
    for seed in args.seeds:
        sdir = runs / f"seed{seed}"
        if "baseline" in args.stages:
            train("baseline", sdir / "baseline", "baseline", seed, src_epochs)
        if "aug" in args.stages:
            train("smartphone_aug", sdir / "smartphone_aug", "smartphone_aug", seed, src_epochs)
        if "finetune" in args.stages:
            for init in args.ft_inits:
                if not source_ready(sdir, init) and not args.dry_run:
                    stage = "baseline" if init == "baseline" else "aug"
                    print(f"[warn] {sdir / init} is missing or outdated - run the '{stage}' stage first; "
                          f"skipping fine-tuning from {init}")
                    continue
                for size in args.ft_sizes:
                    for f in folds:
                        name = f"ft_{init}_k{size}"
                        extra = ["--fold", f, "--init_ckpt", sdir / init / "model.pt", "--init_name", init,
                                 "--subset_size", size]
                        if args.ft_epochs:
                            extra += ["--epochs", args.ft_epochs]
                        if args.ft_lr:
                            extra += ["--lr", args.ft_lr]
                        train(name, sdir / f"{name}_fold{f}", "finetune", seed, extra, subset_size=size, init_name=init)
        if "dann" in args.stages:
            for variant in args.dann_variants:
                for f in folds:
                    extra = ["--fold", f, "--dann_lambda", args.dann_lambda, *src_epochs]
                    if variant == "dann_smartphone_aug":
                        extra += ["--dann_src_aug", "smartphone"]
                    train(variant + args.dann_tag, sdir / f"{variant}{args.dann_tag}_fold{f}", "dann", seed, extra)

    fold_args = ["--folds", *folds] if args.folds is not None else []
    if not args.dry_run:
        if "report" in args.stages:
            run([py, "-m", "domainshift.report", "--runs_dir", runs, "--prep_dir", args.prep_dir,
                 "--n_boot", args.n_boot], args.keep_going)
        if "gradcam" in args.stages:
            run([py, "-m", "domainshift.gradcam", "--runs_dir", runs, "--prep_dir", args.prep_dir,
                 "--seed", args.seeds[0], "--ft_size", args.gradcam_ft_size, *fold_args], args.keep_going)
        if "features" in args.stages:
            run([py, "-m", "domainshift.feature_space", "--runs_dir", runs, "--prep_dir", args.prep_dir,
                 "--seed", args.seeds[0], "--ft_size", args.gradcam_ft_size, *fold_args], args.keep_going)

    if "deploy" in args.stages:
        seed = args.seeds[0]
        sdir = runs / f"seed{seed}"
        recipe = args.deploy_run or best_recipe(runs)
        m = re.fullmatch(r"ft_(baseline|smartphone_aug)_k(\w+)", recipe)
        if not m:
            raise SystemExit(f"--deploy_run must be a fine-tuning recipe ft_<init>_k<k>, got {recipe!r}")
        init, size = m.group(1), m.group(2)
        print(f"deployment recipe: {recipe} (trained on labeled images of all PAD-UFES-20 patients)")
        if not source_ready(sdir, init) and not args.dry_run:
            raise SystemExit(f"{sdir / init} is missing or outdated")
        train(f"deploy_{recipe}", runs / "deploy" / "model", "finetune", seed,
              ["--fold", -1, "--init_ckpt", sdir / init / "model.pt", "--init_name", init, "--subset_size", size],
              subset_size=size, init_name=init)

    if not args.dry_run:
        if "export" in args.stages:
            run([py, "-m", "domainshift.export", "--ckpt", runs / "deploy" / "model" / "model.pt",
                 "--runs_dir", runs, "--out_dir", runs / "deploy" / "mobile_model"], args.keep_going)
        if "writeup" in args.stages:
            run([py, "-m", "domainshift.writeup", "--runs_dir", runs, "--out", runs / "report" / "REPORT.md"],
                args.keep_going)
    if args.dry_run:
        print("\nplan: " + (", ".join(f"{v} to {k}" if k != "skip" else f"{v} up to date" for k, v in plan.items())
                            or "no training stages selected"))


if __name__ == "__main__":
    main()
