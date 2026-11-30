"""Training / prediction engine shared by all methods (baseline, augmentation, fine-tuning, DANN)."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .augment import GPUAugment
from .data import Split, infinite, make_loader
from .metrics import compute_metrics
from .models import Classifier, DomainDiscriminator, dann_lambda, grad_reverse


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainCfg:
    epochs: int = 15
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    steps_per_epoch: int | None = None   # None -> one pass over the training split
    label_smoothing: float = 0.0
    amp: bool = True
    num_workers: int = 2
    img_size: int = 224
    grad_clip: float = 5.0
    freeze_backbone: bool = False
    head_lr_mult: float = 1.0
    dann_max_lambda: float = 0.5
    dann_target_batch: int | None = None  # defaults to batch_size


def save_model(model: Classifier, path, arch_cfg: dict):
    torch.save({"state_dict": model.state_dict(), "config": arch_cfg}, path)


def load_weights(model: Classifier, path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])


@torch.no_grad()
def predict(model: Classifier, split: Split, device, img_size: int, batch_size: int = 128, num_workers: int = 0,
            return_features: bool = False):
    """Softmax probabilities (N,K) for every image in ``split`` (and pooled features if requested)."""
    model.eval()
    prep = GPUAugment(img_size, "eval")
    amp = device.type == "cuda"
    probs, feats = [], []
    for xb, _ in make_loader(split, batch_size, shuffle=False, num_workers=num_workers):
        x = prep(xb.to(device, non_blocking=True))
        with torch.autocast(device.type, enabled=amp):
            logits, f = model(x, return_features=True)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        if return_features:
            feats.append(f.float().cpu())
    probs = torch.cat(probs).numpy()
    if return_features:
        return probs, torch.cat(feats).numpy()
    return probs


def _cosine_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def fit(model: Classifier, train: Split, aug_train: GPUAugment, cfg: TrainCfg, out_dir, *,
        arch_cfg: dict, class_weight: torch.Tensor | None = None, monitors: dict[str, Split] | None = None,
        select_on: str | None = None, target_unlabeled: Split | None = None, aug_target: GPUAugment | None = None,
        resume: bool = True, log=print) -> pd.DataFrame:
    """Train ``model``. Returns the per-epoch history.

    monitors   : name -> Split evaluated after every epoch (balanced accuracy / macro-F1 are logged).
    select_on  : name of a monitor whose balanced accuracy picks the checkpoint kept at the end
                 (``None`` -> keep the last epoch). Monitors that are not ``select_on`` never influence training,
                 they only produce learning curves.
    target_unlabeled : if given, DANN is used: a domain discriminator is trained through a gradient reversal layer
                 on source (``train``) vs. target (labels are never read) features.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    cuda = device.type == "cuda"
    monitors = monitors or {}
    model.to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last)

    bs = min(cfg.batch_size, len(train))
    loader = make_loader(train, bs, shuffle=True, drop_last=len(train) > bs, num_workers=cfg.num_workers)
    spe = cfg.steps_per_epoch or max(1, len(loader))
    batches = infinite(loader)
    dann = target_unlabeled is not None
    if dann:
        tbs = min(cfg.dann_target_batch or cfg.batch_size, len(target_unlabeled))
        tloader = make_loader(target_unlabeled.hide_labels(), tbs, shuffle=True, drop_last=len(target_unlabeled) > tbs,
                              num_workers=cfg.num_workers)
        tbatches = infinite(tloader)
        disc = DomainDiscriminator(model.feat_dim).to(device)
    else:
        disc = None

    if cfg.freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    head_params = list(model.fc.parameters()) + (list(disc.parameters()) if dann else [])
    back_params = [p for p in model.features.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": cfg.lr * cfg.head_lr_mult}]
    if back_params:
        groups.append({"params": back_params, "lr": cfg.lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    total = cfg.epochs * spe
    warm = int(cfg.warmup_epochs * spe)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _cosine_warmup(s, total, warm))
    amp = cfg.amp and cuda
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    cw = class_weight.to(device) if class_weight is not None else None

    history, best, start = [], -1.0, 0
    last_path = out_dir / "last.pt"
    if resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        if disc is not None and st.get("disc"):
            disc.load_state_dict(st["disc"])
        history, best, start = st["history"], st["best"], st["epoch"]
        log(f"  resumed from epoch {start}")

    step = start * spe
    for epoch in range(start, cfg.epochs):
        model.train()
        if cfg.freeze_backbone:
            model.features.eval()
        t0 = time.time()
        acc = {"loss": 0.0, "cls": 0.0, "dom": 0.0, "dom_acc": 0.0}
        for _ in range(spe):
            xb, yb = next(batches)
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            x = aug_train(xb)
            ns = x.shape[0]
            if dann:
                xt, _ = next(tbatches)
                x = torch.cat([x, aug_target(xt.to(device, non_blocking=True))])
            if cuda:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=amp):
                logits, feat = model(x, return_features=True)
                loss_cls = F.cross_entropy(logits[:ns].float(), yb, weight=cw, label_smoothing=cfg.label_smoothing)
                loss = loss_cls
                if dann:
                    lam = dann_lambda(step / max(1, total), cfg.dann_max_lambda)
                    dom_logit = disc(grad_reverse(feat, lam)).float()
                    dom_y = torch.cat([torch.zeros(ns), torch.ones(x.shape[0] - ns)]).to(device)
                    loss_dom = F.binary_cross_entropy_with_logits(dom_logit, dom_y)
                    loss = loss_cls + loss_dom
                    acc["dom"] += loss_dom.item()
                    acc["dom_acc"] += ((dom_logit > 0).float() == dom_y).float().mean().item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            acc["loss"] += loss.item()
            acc["cls"] += loss_cls.item()

        row = {"epoch": epoch + 1, "train_loss": acc["loss"] / spe, "train_cls_loss": acc["cls"] / spe,
               "lr": opt.param_groups[-1]["lr"], "seconds": time.time() - t0}
        if dann:
            row.update(dom_loss=acc["dom"] / spe, dom_acc=acc["dom_acc"] / spe,
                       dann_lambda=dann_lambda(step / max(1, total), cfg.dann_max_lambda))
        for name, split in monitors.items():
            p = predict(model, split, device, cfg.img_size, num_workers=0)
            m = compute_metrics(split.y, p.argmax(1))
            row[f"{name}_ba"], row[f"{name}_f1"] = m["balanced_acc"], m["macro_f1"]
        history.append(row)
        msg = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "lr")
        log(f"  [{epoch + 1}/{cfg.epochs}] {msg}")

        if select_on and row[f"{select_on}_ba"] > best:
            best = row[f"{select_on}_ba"]
            save_model(model, out_dir / "best.pt", arch_cfg)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "disc": disc.state_dict() if disc is not None else None,
                    "history": history, "best": best, "epoch": epoch + 1}, last_path)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    if select_on and (out_dir / "best.pt").exists():
        load_weights(model, out_dir / "best.pt", device)
        log(f"  restored best checkpoint ({select_on} balanced acc {best:.4f})")
    save_model(model, out_dir / "model.pt", arch_cfg)
    if last_path.exists():
        last_path.unlink()  # resume state no longer needed once the run is complete
    return pd.DataFrame(history)


def evaluate_split(model: Classifier, split: Split, device, img_size: int, out_file: Path | None = None) -> dict:
    """Predict, compute metrics and (optionally) store the raw predictions for later aggregation."""
    probs = predict(model, split, device, img_size)
    pred = probs.argmax(1)
    m = compute_metrics(split.y, pred, probs)
    if out_file is not None:
        np.savez_compressed(out_file, probs=probs.astype(np.float32), y=split.y, idx=split.idx,
                            ids=np.asarray(split.ids, dtype=str), groups=np.asarray(split.groups, dtype=str))
    return m
