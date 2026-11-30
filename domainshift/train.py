"""Train one model and evaluate it.

Methods
-------
baseline         train on ISIC 2019 with standard augmentation (source only).
smartphone_aug   same, but with the smartphone-style augmentation chain.
finetune         start from a source checkpoint (--init_ckpt) and fine-tune on a small labeled subset of the
                 PAD-UFES-20 training pool of one fold (--fold, --subset_size).
dann             domain-adversarial training: labeled ISIC + *unlabeled* PAD-UFES-20 pool images of one fold.

For the two target-aware methods the PAD-UFES-20 images of the held-out fold (--fold) are the test set. Their
patients never appear in the labeled subset or in the unlabeled adaptation pool. Running all folds therefore yields
out-of-fold predictions for every PAD-UFES-20 image, which is what ``report.py`` evaluates.

``--method finetune --fold -1`` trains the *deployment* model for the mobile app: the labeled subset is drawn from all
PAD-UFES-20 patients, so there is no held-out PAD data. Its expected PAD performance is the cross-validated result of
the same recipe (see ``export.py``).

Outputs (in --out_dir): model.pt, config.json, history.csv, preds_*.npz, metrics.json, done.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .augment import GPUAugment
from .data import class_weights, load_domain, load_meta, sample_target_subset
from .engine import TrainCfg, evaluate_split, fit, get_device, load_weights, set_seed
from .labels import CLASSES, NUM_CLASSES
from .models import Classifier
from .protocol import protocol_version

METHODS = ("baseline", "smartphone_aug", "finetune", "dann")
MIN_FT_STEPS = 10  # fine-tuning: at least this many updates per epoch (10 epochs -> at least 100 updates)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default=None, help="run name stored in config.json (used by report.py)")
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--no_pretrained", action="store_true", help="do not load ImageNet weights (offline smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--class_weights", default="sqrt", choices=["none", "sqrt", "balanced"])
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--limit_train", type=int, default=0, help="debug: use only N source training images")
    ap.add_argument("--force", action="store_true", help="re-run even if done.json exists")
    # target-aware methods
    ap.add_argument("--fold", type=int, default=None,
                    help="PAD-UFES-20 test fold (finetune / dann); -1 with finetune = deployment model on all of PAD")
    ap.add_argument("--init_ckpt", default=None, help="source checkpoint to start from (finetune; optional for dann)")
    ap.add_argument("--init_name", default=None, help="label of the init checkpoint, stored in config.json")
    ap.add_argument("--subset_size", default="20", help="finetune: images per class (or fraction, or 'all')")
    ap.add_argument("--subset_mode", default="per_class", choices=["per_class", "fraction"])
    ap.add_argument("--steps_per_epoch", type=int, default=None,
                    help=f"default: one pass over the training images; finetune: max({MIN_FT_STEPS}, one pass)")
    ap.add_argument("--ft_mode", default="full", choices=["full", "head"], help="finetune all layers or the classifier only")
    ap.add_argument("--dann_lambda", type=float, default=0.3, help="DANN: maximum gradient-reversal weight")
    ap.add_argument("--dann_src_aug", default="standard", choices=["standard", "smartphone"])
    ap.add_argument("--smartphone_p", type=float, default=0.7,
                    help="share of source samples that receive the smartphone-style chain (smartphone_aug / dann_src_aug)")
    ap.add_argument("--transductive", action="store_true", help="DANN: also use the unlabeled test-fold images")
    return ap


def _defaults(args):
    """Per-method defaults for epochs / learning rate (can be overridden on the command line)."""
    d = {"baseline": (15, 3e-4), "smartphone_aug": (15, 3e-4), "finetune": (10, 5e-5), "dann": (15, 3e-4)}[args.method]
    if args.method == "dann" and args.init_ckpt:
        d = (8, 1e-4)
    epochs = args.epochs if args.epochs is not None else d[0]
    lr = args.lr if args.lr is not None else d[1]
    return epochs, lr


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() and not args.force:
        print(f"[skip] {out} already finished")
        return
    version = protocol_version(args.method, subset_size=args.subset_size, init_name=args.init_name)
    marker = out / "protocol.json"
    if (out / "last.pt").exists():  # never resume an interrupted run that was started with an older protocol
        started_with = json.loads(marker.read_text())["protocol"] if marker.exists() else 1
        if started_with != version:
            print(f"  discarding the resume state of protocol {started_with} (current: {version})")
            (out / "last.pt").unlink()
    marker.write_text(json.dumps({"protocol": version}))
    set_seed(args.seed)
    device = get_device()
    epochs, lr = _defaults(args)
    meta = load_meta(args.prep_dir)
    isic, pad = load_domain(args.prep_dir, "isic"), load_domain(args.prep_dir, "pad")
    s = isic.df["split"]
    src_train, src_val, src_test = isic.split(s == "train"), isic.split(s == "val"), isic.split(s == "test")
    if args.limit_train:
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.permutation(len(src_train))[:args.limit_train])
        src_train = type(src_train)(src_train.arr_path, src_train.idx[keep], src_train.y[keep],
                                    src_train.groups[keep], src_train.ids[keep])

    arch_cfg = {"arch": args.arch, "num_classes": NUM_CLASSES, "dropout": args.dropout, "img_size": args.img_size,
                "classes": CLASSES}
    model = Classifier(args.arch, NUM_CLASSES, pretrained=not args.no_pretrained, dropout=args.dropout)
    if args.init_ckpt:
        load_weights(model, args.init_ckpt)
        print(f"initialised from {args.init_ckpt}")

    cfg = TrainCfg(epochs=epochs, batch_size=args.batch_size, lr=lr, weight_decay=args.weight_decay,
                   label_smoothing=args.label_smoothing, amp=not args.no_amp, num_workers=args.num_workers,
                   img_size=args.img_size, dann_max_lambda=args.dann_lambda, steps_per_epoch=args.steps_per_epoch)

    pad_all = pad.all()
    fold_info = {}
    t0 = time.time()
    print(f"== {args.method} | arch={args.arch} epochs={epochs} lr={lr} seed={args.seed} device={device} ==")

    if args.method in ("baseline", "smartphone_aug"):
        aug = GPUAugment(args.img_size, "standard" if args.method == "baseline" else "smartphone", p_smartphone=args.smartphone_p)
        cw = class_weights(src_train.y, NUM_CLASSES, args.class_weights)
        # PAD-UFES-20 is only *monitored* (learning curves); the checkpoint is chosen on the ISIC validation split.
        hist = fit(model, src_train, aug, cfg, out, arch_cfg=arch_cfg, class_weight=cw,
                   monitors={"isic_val": src_val, "pad_all": pad_all}, select_on="isic_val")
        evals = {"isic_test": src_test, "pad_all": pad_all}

    else:
        if args.fold is None:
            raise SystemExit("--fold is required for finetune / dann")
        deploy = args.fold == -1
        if deploy and args.method != "finetune":
            raise SystemExit("--fold -1 (deployment model) is only defined for finetune")
        assert deploy or 0 <= args.fold < meta["n_folds"]
        fold_col = pad.df["fold"]
        test_fold = None if deploy else pad.split(fold_col == args.fold)
        pool_df = pad.df if deploy else pad.df[fold_col != args.fold]
        fold_info = {"fold": args.fold, "deploy": deploy, "n_pool": len(pool_df),
                     "n_test": 0 if deploy else len(test_fold)}
        monitors = {"isic_val": src_val, "pad_test_fold": test_fold}  # monitor only, never used for selection
        if args.method == "finetune":  # source retention is measured once at the end (ISIC test); skip per-epoch cost
            monitors = {} if deploy else {"pad_test_fold": test_fold}

        if args.method == "finetune":
            if not args.init_ckpt:
                raise SystemExit("--init_ckpt is required for finetune")
            size = args.subset_size if args.subset_size == "all" else float(args.subset_size)
            sub_df = sample_target_subset(pool_df, size, args.subset_mode, seed=args.seed * 1000 + max(args.fold, 0))
            fold_info.update(n_labeled=len(sub_df), subset_size=str(args.subset_size), subset_mode=args.subset_mode,
                             subset_class_counts=np.bincount(sub_df["label_idx"], minlength=NUM_CLASSES).tolist())
            train = pad.split(pad.df["idx"].isin(sub_df["idx"]))
            cfg.freeze_backbone = args.ft_mode == "head"
            if cfg.steps_per_epoch is None:
                # k <= 50 per class: 10 steps per epoch (100 updates). Larger sets ('all'): one full pass per epoch.
                cfg.steps_per_epoch = max(MIN_FT_STEPS, math.ceil(len(train) / cfg.batch_size))
            fold_info["updates"] = cfg.steps_per_epoch * cfg.epochs
            cw = class_weights(train.y, NUM_CLASSES, args.class_weights)
            print(f"  fine-tuning on {len(train)} labeled target images "
                  f"(per class: {dict(zip(CLASSES, fold_info['subset_class_counts']))})")
            hist = fit(model, train, GPUAugment(args.img_size, "standard", pad="reflection"), cfg, out, arch_cfg=arch_cfg,
                       class_weight=cw, monitors=monitors, select_on=None)
        else:  # dann
            tgt = pad.all() if args.transductive else pad.split(fold_col != args.fold)
            fold_info.update(n_unlabeled_target=len(tgt), transductive=args.transductive, dann_pad="reflection")
            cw = class_weights(src_train.y, NUM_CLASSES, args.class_weights)
            # Both domains go through the same padding. Padding only one of them with black would hand the domain
            # discriminator an artificial cue (black rotation corners) that has nothing to do with the real shift.
            src_aug = GPUAugment(args.img_size, args.dann_src_aug, pad="reflection", p_smartphone=args.smartphone_p)
            hist = fit(model, src_train, src_aug, cfg, out, arch_cfg=arch_cfg,
                       class_weight=cw, monitors=monitors, select_on=None, target_unlabeled=tgt,
                       aug_target=GPUAugment(args.img_size, "standard", pad="reflection"))
        evals = {"isic_test": src_test} if deploy else {"isic_test": src_test, f"pad_fold{args.fold}": test_fold}

    # final evaluation with the selected weights
    model.to(device)
    results = {}
    for name, split in evals.items():
        m = evaluate_split(model, split, device, args.img_size, out / f"preds_{name}.npz")
        results[name] = m
        rec = " ".join(f"{c}={r:.2f}" for c, r in zip(CLASSES, m["recall"]))
        print(f"  {name:>12}: BA={m['balanced_acc']:.4f} macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} | recall {rec}")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    config = {**vars(args), "name": args.name or args.method, "protocol": version, "epochs": epochs, "lr": lr,
              "cache_size": meta["cache_size"], "train_cfg": asdict(cfg), **fold_info,
              "minutes": round((time.time() - t0) / 60, 2)}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    (out / "done.json").write_text(json.dumps({"finished": True, "minutes": config["minutes"]}))


if __name__ == "__main__":
    main()
