"""Write the project report (Markdown, English) from the result files of a runs directory.

    python -m domainshift.writeup --runs_dir runs --out runs/report/REPORT.md
    python -m domainshift.writeup --runs_dir result --out docs/REPORT.md      # from a downloaded results folder

It needs only the files that the notebook downloads: seed*/*/{config.json, metrics.json, history.csv} and
report/*.csv; gradcam/, features/, report/dataset_summary.json, deploy/mobile_model/ and deploy/gate/ are used when
present.
Every number in the text is read from these files, and the sentences that interpret them are chosen from the numbers
(for example whether a confidence interval excludes zero), so the report stays consistent after re-training.
Observations that need a person looking at the figures go into <runs_dir>/gradcam/observations.md (Markdown bullet
points); the file belongs to one set of results and is copied into the Grad-CAM section, marked as written by hand.
The sources are listed in references.py and numbered in the order the text cites them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import CLASSES
from .plots import is_sensitivity_run, method_label
from .protocol import is_outdated
from .references import Citations

K_SIZES = ["5", "10", "20", "50"]
ARCH_NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50"}
ARCH_REFS = {"efficientnet_b0": "efficientnet", "resnet50": "resnet"}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
@dataclass
class Run:
    path: Path
    cfg: dict
    metrics: dict


def _csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class Results:
    def __init__(self, runs_dir):
        d = Path(runs_dir)
        self.dir = d
        self.cite = Citations()  # replaced by build() so that every report is numbered from [1]
        self.runs = [Run(p.parent, json.loads(p.read_text()), json.loads((p.parent / "metrics.json").read_text()))
                     for p in sorted(d.glob("seed*/*/config.json")) if (p.parent / "metrics.json").exists()]
        rep = d / "report"
        methods = _csv(rep / "table_methods.csv")
        if not self.runs or methods is None:
            raise SystemExit(f"{d} needs seed*/*/metrics.json and report/table_methods.csv (run the report stage first)")
        self.methods = methods.set_index("run")
        # tagged DANN runs (e.g. another λ) are reported in the DANN section only, never as a method of their own
        self.sensitivity = [r for r in self.methods.index if is_sensitivity_run(r)]
        self.main_methods = self.methods.drop(index=self.sensitivity)
        self.deploy_cfg = _json(d / "deploy" / "model" / "config.json")
        self.per_class = _csv(rep / "table_per_class_recall.csv").set_index("run")
        self.pairs = _csv(rep / "table_pairwise.csv")
        self.per_seed = _csv(rep / "table_per_seed.csv")  # only with several seeds
        self.gap = _csv(rep / "table_domain_gap.csv")
        self.gap_cls = _csv(rep / "table_gap_per_class.csv")
        self.data = _json(rep / "dataset_summary.json")
        self.cam = _csv(d / "gradcam" / "cam_summary.csv")
        self.cam_correct = _csv(d / "gradcam" / "cam_summary_by_correct.csv")
        self.cam_images = _csv(d / "gradcam" / "cam_stats.csv")
        notes = d / "gradcam" / "observations.md"
        self.cam_notes = notes.read_text(encoding="utf-8").strip() if notes.exists() else ""
        self.cam_meta = _json(d / "gradcam" / "cam_meta.json")
        self.features = _csv(d / "features" / "feature_distance.csv")
        if self.features is not None:
            self.features = self.features.set_index("model")
        self.deploy = _json(d / "deploy" / "mobile_model" / "model_info.json")
        self.gate = _json(d / "deploy" / "gate" / "gate_info.json")
        self.gate_report = _json(d / "deploy" / "gate" / "gate_report.json")
        self.energy = _json(d / "deploy" / "gate" / "energy_check.json")  # the check the app used before the gate

    def of(self, name: str) -> list[Run]:
        return [r for r in self.runs if r.cfg.get("name") == name]

    def pad_confusion(self, name: str) -> np.ndarray | None:
        cms = []
        for r in self.of(name):
            fold = r.cfg.get("fold")
            key = "pad_all" if fold is None else f"pad_fold{fold}"
            if key in r.metrics:
                cms.append(np.array(r.metrics[key]["confusion"]))
        return sum(cms) if cms else None

    def config(self, name: str) -> dict:
        runs = self.of(name)
        return runs[0].cfg if runs else {}

    def mean_cfg(self, name: str, key: str):
        vals = [r.cfg[key] for r in self.of(name) if key in r.cfg]
        return float(np.mean(vals)) if vals else None

    def update_range(self, *names: str) -> str | None:
        """Gradient updates over all runs of these recipes, as "100" or "290–300" (it depends on the fold size)."""
        values = []
        for name in names:
            for r in self.of(name):
                steps = r.cfg.get("train_cfg", {}).get("steps_per_epoch")
                n = r.cfg.get("updates") or (steps * r.cfg["epochs"] if steps else None)
                if n:
                    values.append(int(n))
        if not values:
            return None
        lo, hi = min(values), max(values)
        return str(lo) if lo == hi else f"{lo}–{hi}"

    def seed_diffs(self, a: str, b: str) -> list[float] | None:
        """Balanced-accuracy difference a - b for each seed both have; None without per-seed results."""
        if self.per_seed is None:
            return None
        ba = self.per_seed.set_index(["run", "seed"])["ba"]
        shared = sorted(set(self.seeds_of(a)) & set(self.seeds_of(b)))
        return [float(ba[(a, s)] - ba[(b, s)]) for s in shared] or None

    def every_seed(self, a: str, b: str, sign: int) -> bool:
        """Whether a - b has the given sign for every shared seed (True when there is only one seed to check)."""
        diffs = self.seed_diffs(a, b)
        return diffs is None or all(d * sign > 0 for d in diffs)

    def pair(self, a: str, b: str):
        """Row of table_pairwise.csv for the paired difference a - b, or None."""
        if self.pairs is None:
            return None
        hit = self.pairs[(self.pairs.run_a == a) & (self.pairs.run_b == b)]
        return hit.iloc[0] if len(hit) else None

    @property
    def outdated(self) -> list[str]:
        return sorted({r.path.name for r in self.runs if is_outdated(r.cfg)})

    def family_outdated(self, name: str) -> bool:
        return any(is_outdated(r.cfg) for r in self.of(name))

    @property
    def seeds(self) -> list[int]:
        return sorted({int(r.cfg["seed"]) for r in self.runs})

    def seeds_of(self, name: str) -> list[int]:
        return sorted({int(r.cfg["seed"]) for r in self.of(name)})

    @property
    def multi_seed(self) -> bool:
        return len(self.seeds) > 1

    @property
    def analysis_seed(self) -> int:
        """The seed whose models Grad-CAM and the feature-space analysis use."""
        return int((self.cam_meta or {}).get("seed", self.seeds[0]))


# --------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------
def f3(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def signed(v) -> str:
    return f"{v:+.3f}"


def ci(lo, hi) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|",
            *["| " + " | ".join(str(c) for c in r) + " |" for r in rows], ""]


def listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "a clear improvement (the 95% interval is above zero)"
    if hi < 0:
        return "a clear drop (the 95% interval is below zero)"
    return "no clear difference (the 95% interval includes zero)"


def verdict_for(res: Results, run: str, lo: float, hi: float) -> str:
    """verdict() for a method against the baseline; with several seeds "clear" also needs every seed to agree."""
    if not res.multi_seed:
        return verdict(lo, hi)
    where = against(lo, hi)
    if where == "unclear":
        return verdict(lo, hi)
    sign, word = (1, "improvement") if where == "above" else (-1, "drop")
    if res.every_seed(run, "baseline", sign):
        return f"a clear {word} (the 95% interval is {where} zero, with every seed)"
    return f"{'an' if sign > 0 else 'a'} {word} on average (the 95% interval is {where} zero, but not with every seed)"


def seed_range(values: list[float], digits: int = 3) -> str:
    return f"{min(values):+.{digits}f} to {max(values):+.{digits}f}"


def seed_recall_changes(res: Results, run: str, cls: str) -> list[float]:
    """Per-seed change of one class's recall on all of PAD-UFES-20 against the baseline (source-only models)."""
    def recall(name):
        return {int(r.cfg["seed"]): r.metrics["pad_all"]["recall"][CLASSES.index(cls)]
                for r in res.of(name) if "pad_all" in r.metrics}
    a, b = recall(run), recall("baseline")
    return [a[s] - b[s] for s in sorted(set(a) & set(b))]


def criterion(res: Results) -> str:
    return "paired 95% interval above zero" + (" and a gain with every seed" if res.multi_seed else "")


def k_label(k: str) -> str:
    return "'all'" if k == "all" else f"k={k}"


def seed_text(seeds: list[int]) -> str:
    return f"seed{'s' if len(seeds) > 1 else ''} {listing([str(s) for s in seeds])}"


def with_sd(value: float, sd) -> str:
    """"0.341 ± 0.004" when a spread over training seeds exists, "0.341" otherwise."""
    return f3(value) if sd is None or np.isnan(sd) else f"{value:.3f} ± {sd:.3f}"


def against(lo: float, hi: float) -> str:
    """Where a paired 95% interval of a difference lies: "above", "below" or "unclear" (it includes zero)."""
    return "above" if lo > 0 else "below" if hi < 0 else "unclear"


def lambda_of(res: Results, run: str):
    return res.config(run).get("dann_lambda", "?")


def lambda_robustness(res: Results) -> str | None:
    """One sentence on whether DANN's result against the baseline holds for every tested λ."""
    variants = [r for r in res.sensitivity if not r.startswith("dann_smartphone_aug")]
    if not variants or "dann" not in res.methods.index:
        return None
    runs = ["dann", *variants]
    verdicts = {r: against(res.methods.loc[r, "d_ba_lo"], res.methods.loc[r, "d_ba_hi"]) for r in runs}
    values = listing([f"λ = {lambda_of(res, r)}" for r in runs])
    words = {"above": "clearly above the baseline", "below": "clearly below the baseline",
             "unclear": "not clearly different from the baseline"}
    if len(set(verdicts.values())) == 1:
        text = f"For every tested value ({values}), DANN was {words[verdicts['dann']]}"
        if verdicts["dann"] == "below":
            text += ", so the negative result does not depend on this choice within the tested values"
        return text + "."
    parts = "; ".join(f"λ = {lambda_of(res, r)}: {words[v]}" for r, v in verdicts.items())
    return (f"The result depends on λ ({parts}). The main result is the pre-specified λ = {lambda_of(res, 'dann')}; "
            "another value must not be chosen on the test folds.")


def interval_note(res: Results, pairs: dict, sign: int) -> str:
    """For differences that all point the same way, say for which subset sizes the paired 95% interval agrees.
    ``pairs`` maps a subset size to (run_a, run_b); ``sign`` is +1 (a above b) or -1 (a below b)."""
    rows = {k: res.pair(a, b) for k, (a, b) in pairs.items()}
    tested = [k for k in rows if rows[k] is not None]
    if not tested:
        return " (point estimates)."
    side = "above" if sign > 0 else "below"
    clear = [k for k in tested if (rows[k].d_ba_lo > 0 if sign > 0 else rows[k].d_ba_hi < 0)
             and res.every_seed(*pairs[k], sign)]  # with several seeds every seed has to agree as well
    agree, agreeing = (", and every seed agrees", " with every seed agreeing") if res.multi_seed else ("", "")
    if len(clear) == len(tested):
        return (f"; the paired 95% interval is {side} zero{agree}." if len(tested) == 1
                else f"; every paired 95% interval is {side} zero{agree}.")
    if clear:
        return (f", but the paired 95% interval is {side} zero{agreeing} only for "
                f"{listing([k_label(k) for k in clear])}.")
    return f", but no paired 95% interval excludes zero{agreeing}."


def figure(res: Results, out: Path, rel: str, caption: str) -> list[str]:
    path = res.dir / rel
    if not path.exists():
        return []
    link = Path(os.path.relpath(path, out.parent)).as_posix()
    return [f"![{caption}]({link.replace(' ', '%20')})", "", f"*{caption}*", ""]


# --------------------------------------------------------------------------------------
# Facts used in several places
# --------------------------------------------------------------------------------------
def facts(res: Results) -> dict:
    g = res.gap[res.gap["model"] == "Baseline (ISIC only)"].set_index("metric")
    m = res.main_methods
    out = {"gap_ba": g.loc["Balanced accuracy"], "gap_f1": g.loc["Macro-F1"], "gap_acc": g.loc["Accuracy"]}
    small = [r for r in m.index if r != "baseline" and not r.endswith("_kall")]
    out["best"] = m.loc[small, "ba"].idxmax() if small else None
    out["ft_base"] = {k: m.loc[f"ft_baseline_k{k}"] for k in [*K_SIZES, "all"] if f"ft_baseline_k{k}" in m.index}
    out["ft_aug"] = {k: m.loc[f"ft_smartphone_aug_k{k}"] for k in [*K_SIZES, "all"]
                     if f"ft_smartphone_aug_k{k}" in m.index}
    return out


def full_pool_best(res: Results, above: float) -> tuple[str, str] | None:
    """The best 'all' fine-tuning run if it beats ``above``, with " (≈N images)" for the text."""
    m = res.methods
    full = [r for r in m.index if r.endswith("_kall") and m.loc[r, "ba"] > above]
    if not full:
        return None
    top = max(full, key=lambda r: m.loc[r, "ba"])
    n = res.mean_cfg(top, "n_labeled")
    return top, (f" (≈{n:.0f} images)" if n else "")


def clearly_above(res: Results, run_a: str, sizes: list[str], run_b: str) -> list[str] | None:
    """Sizes k for which run_a.format(k) is above run_b with a paired 95% interval above zero (and, with several seeds,
    with every seed); None if not computed."""
    rows = {k: res.pair(run_a.format(k), run_b) for k in sizes}
    tested = [k for k in sizes if rows[k] is not None]
    return ([k for k in tested if rows[k].d_ba_lo > 0 and res.every_seed(run_a.format(k), run_b, 1)]
            if tested else None)


# --------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------
def abstract(res, fx) -> list[str]:
    ga, gf, m = fx["gap_ba"], fx["gap_f1"], res.methods
    s = (f"Skin-lesion classifiers are usually trained on dermoscopic images, while primary care and teledermatology work "
         f"with smartphone photos. We trained a convolutional network on ISIC 2019 and tested it on PAD-UFES-20 smartphone "
         f"images for the six classes the two datasets share. Balanced accuracy fell from {f3(ga.in_domain)} on held-out "
         f"ISIC lesions to {f3(ga.cross_domain)} on PAD-UFES-20 (gap {f3(ga.gap_abs)}, 95% CI {ci(ga.gap_lo, ga.gap_hi)}); "
         f"macro-F1 fell from {f3(gf.in_domain)} to {f3(gf.cross_domain)}. We compared smartphone-style augmentation, "
         f"fine-tuning on small labeled PAD-UFES-20 subsets and domain-adversarial training (DANN), always testing on "
         f"patients that the adapted model had not seen.")
    if fx["best"]:
        b = m.loc[fx["best"]]
        s += (f" The best method using at most a small labeled target subset was *{method_label(fx['best'])}* with "
              f"balanced accuracy {f3(b.ba)} {ci(b.ba_lo, b.ba_hi)}, which recovers {b.gap_recovered_pct:.0f}% of the gap.")
        full = full_pool_best(res, b.ba)
        if full:
            r, n = m.loc[full[0]], full[1]
            s += (f" Fine-tuning on every labeled image of the training folds{n} reached {f3(r.ba)} "
                  f"{ci(r.ba_lo, r.ba_hi)} ({r.gap_recovered_pct:.0f}% of the gap).")
    if "smartphone_aug" in m.index:
        a = m.loc["smartphone_aug"]
        per_seed = res.seed_diffs("smartphone_aug", "baseline") if res.multi_seed else None
        s += (f" Augmentation alone, without target data, changed balanced accuracy by {signed(a.d_ba)}"
              + (f" ({seed_range(per_seed)} with single seeds)." if per_seed else "."))
    if "dann" in m.index:
        d = m.loc["dann"]
        s += f" DANN, with unlabeled target images, changed it by {signed(d.d_ba)} {ci(d.d_ba_lo, d.d_ba_hi)}"
        variants = [r for r in res.sensitivity if not r.startswith("dann_smartphone_aug")]
        same = {against(m.loc[r, "d_ba_lo"], m.loc[r, "d_ba_hi"]) for r in variants}
        if variants and same == {against(d.d_ba_lo, d.d_ba_hi)}:
            s += f" (the same conclusion with {listing([f'λ = {lambda_of(res, r)}' for r in variants])})"
        elif variants:
            s += " (" + "; ".join(f"with λ = {lambda_of(res, r)}, {seed_text(res.seeds_of(r))} only: "
                                  f"{signed(m.loc[r, 'd_ba'])} {ci(m.loc[r, 'd_ba_lo'], m.loc[r, 'd_ba_hi'])}"
                                  for r in variants) + ")"
        s += "."
    if res.multi_seed:
        s += f" All runs were repeated with {len(res.seeds)} training seeds."
    return ["## Abstract", "", s, ""]


def introduction() -> list[str]:
    return ["## 1. Introduction", "",
            "Dermoscopy gives standardized, magnified, evenly lit images; a smartphone photo taken in a clinic differs in "
            "scale, framing, lighting, colour, focus and background, and the patients differ too. A model that looks good "
            "on dermoscopic test data may therefore fail where it would be used. This project asks:", "",
            "1. How much performance is lost when a CNN trained on dermoscopic images is applied to smartphone images?",
            "2. How much of that loss do three adaptation strategies recover: smartphone-style augmentation, "
            "fine-tuning with a few labeled target images, and unsupervised domain adaptation (DANN)?",
            "3. Where does the model look in each domain (Grad-CAM)?", ""]


def data_section(res) -> list[str]:
    md = ["## 2. Data", "",
          "**Source:** ISIC 2019 training set, dermoscopy (Kaggle: `salviohexia/isic-2019-skin-lesion-images-for-"
          f"classification`) {res.cite('ham10000', 'isbi2017', 'bcn20000')}. **Target:** PAD-UFES-20, smartphone photos "
          f"(Kaggle: `mahdavi1202/skin-cancer`) {res.cite('padufes20')}.", "",
          "### 2.1 Label harmonization", ""]
    md += table(["shared class", "ISIC 2019", "PAD-UFES-20"],
                [["AK (actinic keratosis)", "AK", "ACK"], ["BCC (basal cell carcinoma)", "BCC", "BCC"],
                 ["MEL (melanoma)", "MEL", "MEL"], ["NV (melanocytic nevus)", "NV", "NEV"],
                 ["SCC (squamous cell carcinoma)", "SCC", "SCC"], ["BKL (benign keratosis-like)", "BKL", "SEK"]])
    md += ["ISIC classes without a PAD-UFES-20 counterpart (dermatofibroma, vascular lesions) are removed. The mapping "
           "is not exact: ISIC BKL also contains solar lentigo and lichen-planus-like keratosis "
           f"{res.cite('isic2019')}, whereas PAD-UFES-20 SEK is seborrheic keratosis only {res.cite('padufes20')}.", "",
           "### 2.2 Splits and leakage control", "",
           "* ISIC 2019: 70 / 10 / 20 train / validation / test, stratified by class and grouped by `lesion_id`. ISIC "
           "provides no patient identifier, so the split is at lesion level.",
           "* PAD-UFES-20: five stratified folds grouped by `patient_id`. Adapted models are tested on a fold whose "
           "patients were not used for adaptation.", ""]
    if res.data:
        for key, title in (("isic", "ISIC 2019"), ("pad", "PAD-UFES-20")):
            d = res.data[key]
            head = [f"fold {p}" if key == "pad" else p for p in d["partitions"]]
            rows = [[c, *d["counts"][c], sum(d["counts"][c])] for c in CLASSES]
            rows.append(["total", *np.sum([d["counts"][c] for c in CLASSES], 0).tolist(), d["n_images"]])
            note = (f" {d['images_without_lesion_id']} images ({100 * d['images_without_lesion_id'] / d['n_images']:.1f}%) "
                    "have no `lesion_id` and form single-image groups." if key == "isic" else "")
            md += [f"**{title}:** {d['n_images']} images, {d['n_groups']} {d['grouped_by']} groups; groups appearing in more "
                   f"than one partition: {d['groups_in_more_than_one_partition']}.{note}", ""]
            md += table(["class", *head, "total"], rows)
    elif res.gap_cls is not None:
        g = res.gap_cls[res.gap_cls["model"] == "Baseline (ISIC only)"]
        md += ["Test-set sizes per class:", ""]
        md += table(["class", "ISIC test", "PAD-UFES-20 (all)"],
                    [[r["class"], r.n_in_domain, r.n_cross_domain] for _, r in g.iterrows()]
                    + [["total", g.n_in_domain.sum(), g.n_cross_domain.sum()]])
    return md


def methods_section(res, out) -> list[str]:
    b = res.config("baseline")
    ft = res.config("ft_baseline_k20") or res.config("ft_baseline_k5")
    dann = res.config("dann")
    all_updates = res.update_range("ft_baseline_kall", "ft_smartphone_aug_kall")
    small_updates = res.update_range(*[f"ft_{i}_k{k}" for i in ("baseline", "smartphone_aug") for k in K_SIZES])
    dann_pad = ("Source and target images receive the same geometric augmentation and the same reflection padding, so "
                "padding artifacts cannot reveal the domain." if dann.get("dann_pad") == "reflection" else
                "**In the runs reported here the source images were padded with black while the target images were "
                "mirrored, which gives the discriminator an artificial cue; this was fixed in protocol 2.**") if dann else ""
    arch = b.get("arch", "efficientnet_b0")
    updates = (f"{small_updates} updates for every subset size" if all_updates in (None, small_updates)
               else f"{small_updates} updates for k ≤ 50 and {all_updates} for 'all' (at least one pass over the data per epoch)")
    sensitivity = ""
    if res.sensitivity:
        values = listing([f"λ = {lambda_of(res, r)}" for r in res.sensitivity])
        used = sorted({s for r in res.sensitivity for s in res.seeds_of(r)})
        sensitivity = (f" As a sensitivity check, DANN was also run with {values}"
                       + (f" ({seed_text(used)} only, compared with the same seed)" if used != res.seeds else "") + ".")
    repeats = ""
    if res.multi_seed:
        repeats = (f" Every training run is repeated with {len(res.seeds)} seeds ({listing([str(s) for s in res.seeds])}); "
                   "the seed also picks which target images are labeled for fine-tuning. Reported values are means over "
                   "the seeds, ± is the standard deviation across them, and the bootstrap intervals are for the mean over "
                   "the seeds.")
    md = ["## 3. Methods", "",
          f"**Model.** torchvision {ARCH_NAMES.get(arch, arch)}"
          f"{' ' + res.cite(ARCH_REFS[arch]) if arch in ARCH_REFS else ''} in PyTorch {res.cite('pytorch')}, "
          f"pretrained on ImageNet {res.cite('imagenet')}, with global average pooling, "
          f"dropout {b.get('dropout', 0.2)} and a linear layer with six outputs. Images are decoded once (EXIF "
          f"orientation applied), centre-cropped and resized to 256 px; the network sees {b.get('img_size', 224)} px.", "",
          f"**Source training (baseline).** AdamW {res.cite('adamw')} (learning rate {b.get('lr', 3e-4)}, weight decay "
          f"{b.get('weight_decay', 1e-4)}), cosine schedule {res.cite('sgdr')} with one warm-up epoch, "
          f"{b.get('epochs', 15)} epochs, batch {b.get('batch_size', 64)}, mixed precision {res.cite('amp')}, "
          "cross-entropy weighted by the square root of the inverse class "
          "frequency. Standard augmentation: rotation, flips, zoom, shift and mild colour jitter. The checkpoint with the "
          "best ISIC *validation* balanced accuracy is kept; PAD-UFES-20 is only plotted per epoch and never used for "
          "selection.", "",
          f"**Smartphone-style augmentation.** For {100 * b.get('smartphone_p', 0.7):.0f}% of the training samples: the "
          "black dermoscope surround is filled with the image's own skin colour; zoom-out with textured skin-coloured "
          "borders; white-balance, gamma, exposure and saturation changes; uneven illumination and specular glare; "
          "defocus and motion blur, resolution loss; sensor noise and JPEG artifacts. The remaining samples get the "
          "standard augmentation.", "",
          *figure(res, out, "report/aug_preview.png", "ISIC images with the standard and the smartphone-style "
                  "augmentation, next to real PAD-UFES-20 photos. The smartphone-style augmentation replaces the black "
                  "surround, but the circular outline of the dermoscope field can remain visible"),
          "**Fine-tuning.** Starting from the baseline or from the augmentation model, all layers are trained on k labeled "
          "PAD-UFES-20 images per class (k = 5, 10, 20, 50) drawn from the four training folds, or on every labeled image "
          f"of those folds ('all'). AdamW, learning rate {ft.get('lr', 5e-5)}, {ft.get('epochs', 10)} epochs, "
          f"{updates}; the last model is evaluated (no target labels are used for model selection). Performance on the "
          "ISIC test set is also measured.", "",
          f"**DANN.** A discriminator (two hidden layers of 512 units) on the pooled features is connected through a "
          f"gradient-reversal layer {res.cite('grl', 'dann')} whose weight rises with the Ganin–Lempitsky schedule "
          f"{res.cite('grl')} to λ = "
          f"{dann.get('dann_lambda', 0.3)}. Source: labeled ISIC training images; target: the *unlabeled* images of the "
          f"four training folds. The last epoch is evaluated. {dann_pad}{sensitivity}", "",
          "**Evaluation.** Balanced accuracy, macro-F1 and per-class recall (plus accuracy). Source-only models are tested "
          "on all PAD-UFES-20 images; fine-tuned and DANN models on the held-out fold, which over five folds gives one "
          f"out-of-fold prediction for every image. 95% intervals are cluster bootstrap intervals "
          f"{res.cite('cluster_bootstrap')} over patients (ISIC: "
          "lesions) with 1000 resamples; differences between two methods use the same resamples (paired). *Gap "
          "recovered* = (BA of the method − BA of the baseline on PAD) / (BA of the baseline on ISIC − BA of the "
          f"baseline on PAD).{repeats}", "",
          f"**Grad-CAM** {res.cite('gradcam')} is computed on the last convolutional map for the predicted class. Because "
          "neither dataset has "
          "lesion masks, we report descriptive measures: centre focus (share of the map in the central disc divided by its "
          "area share), peripheral attention (the same for the outer ring), normalized entropy and the overlap of the "
          f"strongest 20% region with the baseline's. **Feature space:** t-SNE {res.cite('tsne')} and the proxy "
          f"A-distance {res.cite('a_distance', 'dann')} (2·(1−2·error) of "
          "a cross-validated linear domain classifier on the pooled features).", ""]
    return md


def gap_section(res, fx, out) -> list[str]:
    md = ["## 4. Results", "", "### 4.1 In-domain performance and domain gap", "",
          "The same baseline model on the held-out ISIC test split and, zero-shot, on all PAD-UFES-20 images:", ""]
    rows = [[name, f"{with_sd(r.in_domain, r.get('in_sd'))} {ci(r.in_lo, r.in_hi)}",
             f"{with_sd(r.cross_domain, r.get('cross_sd'))} {ci(r.cross_lo, r.cross_hi)}",
             f"{f3(r.gap_abs)} {ci(r.gap_lo, r.gap_hi)}", f"{r.gap_rel_pct:.0f}%"]
            for name, r in (("Balanced accuracy", fx["gap_ba"]), ("Macro-F1", fx["gap_f1"]), ("Accuracy", fx["gap_acc"]))]
    md += table(["metric", "ISIC test", "PAD-UFES-20", "gap [95% CI]", "relative"], rows)
    g = res.gap_cls[res.gap_cls["model"] == "Baseline (ISIC only)"]
    md += table(["class", "n (ISIC)", "n (PAD)", "recall ISIC", "recall PAD", "drop [95% CI]"],
                [[r["class"], r.n_in_domain, r.n_cross_domain, f3(r.recall_in_domain), f3(r.recall_cross_domain),
                  f"{f3(r['drop'])} {ci(r.drop_lo, r.drop_hi)}"] for _, r in g.iterrows()])
    ordered = g.sort_values("drop", ascending=False)
    worst = [f"{r['class']} (−{r['drop']:.2f})" for _, r in ordered.head(3).iterrows() if r["drop"] > 0]
    least = ordered.iloc[-1]
    s = f"The largest recall losses are in {listing(worst)}" if worst else "No class loses recall"
    s += (f"; {least['class']} is affected least (−{least['drop']:.2f})." if least["drop"] > 0
          else f"; recall of {least['class']} does not drop ({-least['drop']:+.2f}).")
    n_pad = int(g.n_cross_domain.sum())
    majority = g.loc[g.n_cross_domain.idxmax()]
    acc, share = fx["gap_acc"].cross_domain, majority.n_cross_domain / n_pad
    s += (f" On PAD-UFES-20 the baseline's accuracy ({f3(acc)}) is "
          + ("**below** that of always predicting " if acc < share else "above that of always predicting ")
          + f"{majority['class']} ({share:.3f}).")
    cm = res.pad_confusion("baseline")
    if cm is not None:
        pred, true = cm.sum(0) / cm.sum(), cm.sum(1) / cm.sum()
        i = int(np.argmax(pred - true))
        s += (f" It predicts {CLASSES[i]} for {100 * pred[i]:.0f}% of the smartphone images, although only "
              f"{100 * true[i]:.0f}% belong to that class.")
    md += [s, ""]
    md += figure(res, out, "report/fig_domain_gap_baseline.png", "Domain gap of the baseline")
    md += figure(res, out, "report/fig_confusion_baseline.png", "Confusion matrices of the baseline, in- and cross-domain"
                 + (" (pooled over the seeds)" if res.multi_seed else ""))
    return md


def comparison_section(res, fx, out) -> list[str]:
    m = res.main_methods
    md = ["### 4.2 Adaptation strategies on PAD-UFES-20", ""]
    rows = []
    for run, r in m.iterrows():
        delta = "–" if run == "baseline" else f"{signed(r.d_ba)} {ci(r.d_ba_lo, r.d_ba_hi)}"
        rec = "–" if run == "baseline" else f"{r.gap_recovered_pct:.0f}%"
        rows.append([method_label(run), f"{with_sd(r.ba, r.get('ba_sd'))} {ci(r.ba_lo, r.ba_hi)}",
                     f"{with_sd(r.f1, r.get('f1_sd'))} {ci(r.f1_lo, r.f1_hi)}", delta, rec, f3(r.isic_test_ba)])
    header = ["method", "balanced acc. [95% CI]", "macro-F1 [95% CI]", "ΔBA vs baseline [95% CI]", "gap recovered",
              "ISIC-test BA"]
    if res.multi_seed and m.n_seeds.nunique() > 1:  # some method has fewer seeds than the others
        header.append("seeds")
        rows = [row + [int(n)] for row, n in zip(rows, m.n_seeds)]
    md += table(header, rows)
    md += ["Per-class recall on PAD-UFES-20:", ""]
    md += table(["method", *CLASSES], [[method_label(run), *[f"{res.per_class.loc[run, c]:.2f}" for c in CLASSES]]
                                       for run in m.index])
    md += figure(res, out, "report/fig_methods.png", "All methods on the same PAD-UFES-20 images")

    findings = []
    if "smartphone_aug" in m.index:
        a = m.loc["smartphone_aug"]
        diff = res.per_class.loc["smartphone_aug", CLASSES] - res.per_class.loc["baseline", CLASSES]
        diff = diff.astype(float)
        up, down = diff.idxmax(), diff.idxmin()
        text = (f"**Smartphone-style augmentation** (no target data) changed balanced accuracy by {signed(a.d_ba)} "
                f"{ci(a.d_ba_lo, a.d_ba_hi)}: {verdict_for(res, 'smartphone_aug', a.d_ba_lo, a.d_ba_hi)}.")
        per_seed = res.seed_diffs("smartphone_aug", "baseline") if res.multi_seed else None
        if per_seed:
            text += f" With single seeds the change ranged from {seed_range(per_seed)}."
        text += f" The largest recall gain is in {up} ({diff[up]:+.2f})"
        if diff[down] <= -0.005:  # not "-0.00"
            text += f" and the largest loss in {down} ({diff[down]:+.2f}"
            changes = seed_recall_changes(res, "smartphone_aug", down) if res.multi_seed else []
            text += (f"; {seed_range(changes, 2)} with single seeds)." if changes else ").")
        else:
            text += "; no class lost recall."
        text += f" Its ISIC-test balanced accuracy is {f3(a.isic_test_ba)} (baseline {f3(m.loc['baseline', 'isic_test_ba'])})."
        findings.append(text)
    base = fx["ft_base"]
    ks = [k for k in K_SIZES if k in base]
    if ks:
        values = [base[k].ba for k in ks]
        trend = ("was run for one subset size only" if len(values) < 2
                 else "rises with every increase of k" if all(x < y for x, y in zip(values, values[1:]))
                 else "does not rise monotonically with k")
        labeled = {k: res.mean_cfg(f"ft_baseline_k{k}", "n_labeled") for k in ks}
        listed = ", ".join(f"k={k}: {f3(base[k].ba)}" + (f" (≈{labeled[k]:.0f} labeled images)" if labeled[k] else "")
                           for k in ks)
        first = base[ks[0]]
        findings.append(f"**Fine-tuning from the baseline** {trend} ({listed}). Already with k={ks[0]} the change against "
                        f"the baseline is {signed(first.d_ba)} {ci(first.d_ba_lo, first.d_ba_hi)}.")
    aug = fx["ft_aug"]
    common = [k for k in [*K_SIZES, "all"] if k in base and k in aug]
    if common:
        diffs = {k: aug[k].ba - base[k].ba for k in common}
        which = "for every subset size" if len(common) > 1 else "for the tested subset size"
        pairs = {k: (f"ft_smartphone_aug_k{k}", f"ft_baseline_k{k}") for k in common}
        if all(v > 0 for v in diffs.values()):
            low, high = f"{min(diffs.values()):.3f}", f"{max(diffs.values()):.3f}"
            text = (f"**Starting from the augmentation model** instead of the baseline gave a higher balanced accuracy "
                    f"{which} (by {low if low == high else f'{low} to {high}'}){interval_note(res, pairs, +1)}")
        elif all(v < 0 for v in diffs.values()):
            text = (f"**Starting from the augmentation model** instead of the baseline gave a lower balanced accuracy "
                    f"{which}{interval_note(res, pairs, -1)}")
        else:
            text = ("**Starting from the augmentation model** gave mixed results: " +
                    ", ".join(f"{k_label(k)}: {v:+.3f}" for k, v in diffs.items()) +
                    " (relative to the baseline start).")
        findings.append(text)
    for init, series, start in (("baseline", base, "from the baseline"), ("smartphone_aug", aug, "from the augmentation model")):
        small = [k for k in K_SIZES if k in series]
        if "all" in series and small:
            best_k = max(small, key=lambda k: series[k].ba)
            n_all = res.mean_cfg(f"ft_{init}_kall", "n_labeled")
            upd = res.update_range(f"ft_{init}_kall")
            size = f"≈{n_all:.0f} labeled images, {upd} updates" if n_all and upd else "all labeled pool images"
            if series["all"].ba < series[best_k].ba:
                findings.append(f"**'All'** {start} ({size}) reached {f3(series['all'].ba)}, below k={best_k} "
                                f"({f3(series[best_k].ba)}). It is therefore not an upper bound: the full pool is "
                                "strongly class-imbalanced and the low-learning-rate, 10-epoch schedule was not tuned for it.")
            else:
                findings.append(f"**'All'** {start} ({size}) reached {f3(series['all'].ba)}, compared with "
                                f"{f3(series[best_k].ba)} for k={best_k}.")
    if fx["best"]:
        b = m.loc[fx["best"]]
        rec = res.per_class.loc[fx["best"], CLASSES].astype(float)
        weak = rec.idxmin()
        findings.append(f"**Best method (small target subset or none): {method_label(fx['best'])}**, balanced accuracy "
                        f"{f3(b.ba)} {ci(b.ba_lo, b.ba_hi)}, macro-F1 {f3(b.f1)}, {b.gap_recovered_pct:.0f}% of the gap "
                        f"recovered. Its weakest class is {weak} (recall {rec[weak]:.2f}).")
    ft_runs = [r for r in m.index if r.startswith("ft_")]
    if ft_runs:
        lo, hi = m.loc[ft_runs, "isic_test_ba"].min(), m.loc[ft_runs, "isic_test_ba"].max()
        ref = m.loc["baseline", "isic_test_ba"]
        word = "costs source-domain performance" if hi < ref else "changes source-domain performance"
        findings.append(f"**Fine-tuning {word}:** ISIC-test balanced accuracy of the fine-tuned models is "
                        f"{lo:.3f}–{hi:.3f}, against {ref:.3f} for the baseline.")
    md += [f"* {t}" for t in findings] + [""]
    md += figure(res, out, "report/fig_finetune_curve.png", "Recovery against the amount of labeled target data")
    md += figure(res, out, "report/fig_per_class_recall.png", "Per-class recall and change against the baseline")
    return md


def dann_section(res, fx, out) -> list[str]:
    m = res.methods
    if "dann" not in m.index:
        return []
    d = m.loc["dann"]
    md = ["### 4.3 Unsupervised domain adaptation (DANN)", ""]
    text = (f"DANN changed balanced accuracy on held-out PAD-UFES-20 patients by {signed(d.d_ba)} "
            f"{ci(d.d_ba_lo, d.d_ba_hi)}: {verdict_for(res, 'dann', d.d_ba_lo, d.d_ba_hi)}.")
    cm, base_cm = res.pad_confusion("dann"), res.pad_confusion("baseline")
    if cm is not None and base_cm is not None:
        pred, true = cm.sum(0) / cm.sum(), cm.sum(1) / cm.sum()
        i = int(np.argmax(pred - true))
        text += (f" It assigns {CLASSES[i]} to {100 * pred[i]:.0f}% of the smartphone images (true share "
                 f"{100 * true[i]:.0f}%; baseline {100 * base_cm.sum(0)[i] / base_cm.sum():.0f}%).")
    final_acc = []
    for r in res.of("dann"):
        h = r.path / "history.csv"
        if h.exists():
            final_acc.append(pd.read_csv(h)["dom_acc"].iloc[-1])
    if final_acc:
        text += (f" At the end of training the domain discriminator reached {np.mean(final_acc):.2f} accuracy on the "
                 "training batches (0.50 would mean it cannot tell the domains apart).")
    md += [text, ""]
    f = res.features
    if f is not None and {"baseline", "dann"} <= set(f.index):
        before, after = f.loc["baseline", "proxy_a_distance"], f.loc["dann", "proxy_a_distance"]
        text = (f"The proxy A-distance between ISIC and PAD-UFES-20 features went from {before:.2f} (baseline) to "
                f"{after:.2f}" + (f" (seed-{res.analysis_seed} models)" if res.multi_seed else "") + ".")
        if after < before - 0.3 and d.d_ba_lo <= 0:
            outcome = "while balanced accuracy fell" if d.d_ba_hi < 0 else "without a clear gain in balanced accuracy"
            text += (f" DANN made the two domains much harder to tell apart {outcome}: aligning the overall feature "
                     "distributions does not guarantee that each class is aligned with itself. A likely reason is the large "
                     "difference in class frequencies (ISIC is dominated by NV, PAD-UFES-20 by BCC and AK), a known risk of "
                     f"adversarial alignment {res.cite('invariant_limits', 'label_shift')}; we did not test this "
                     "explanation separately.")
        elif d.d_ba_lo > 0:
            text += " The better alignment came with better target performance."
        if res.family_outdated("dann"):
            text += " In these preliminary runs the padding artifact described in Section 3 may also have contributed."
        md += [text, ""]
    extra = [r for r in m.index if r.startswith("dann") and r != "dann"]
    if extra:
        md += ["Additional DANN runs (sensitivity analysis; the main result above is the pre-specified λ). Differences "
               "compare the same seeds:", ""]
        rows = []
        for r in extra:
            x = m.loc[r]
            main_run = "dann_smartphone_aug" if r.startswith("dann_smartphone_aug") and r != "dann_smartphone_aug" else "dann"
            pair = res.pair(r, main_run)
            versus = (f"{signed(pair.d_ba)} {ci(pair.d_ba_lo, pair.d_ba_hi)}"
                      if pair is not None and r != main_run else "–")
            rows.append([method_label(r), res.config(r).get("dann_lambda", "–"), res.config(r).get("dann_src_aug", "–"),
                         listing([str(s) for s in res.seeds_of(r)]), f"{f3(x.ba)} {ci(x.ba_lo, x.ba_hi)}",
                         f"{signed(x.d_ba)} {ci(x.d_ba_lo, x.d_ba_hi)}", versus])
        md += table(["run", "λ max", "source augmentation", "seeds", "balanced acc. [95% CI]", "ΔBA vs baseline [95% CI]",
                     "ΔBA vs main DANN [95% CI]"], rows)
        robust = lambda_robustness(res)
        if robust:
            md += [robust, ""]
    md += figure(res, out, "report/fig_training_curves.png", "Training curves; right: DANN with discriminator accuracy"
                 + (f" (seed {res.seeds[0]})" if res.multi_seed else ""))
    return md


def peripheral_outliers(res: Results) -> str | None:
    """A model that on ISIC test images looks at the periphery far more often than the baseline does is worth a warning,
    even when its average looks normal."""
    s = res.cam_images
    if s is None or "baseline" not in set(s.model):
        return None
    s = s[s.domain == "isic"]
    counts = (s.border_ratio > 1).groupby(s.model).sum()
    if "baseline" not in counts or len(counts) < 2:
        return None
    worst = counts.drop("baseline").idxmax()
    n, n_base = int(counts[worst]), int(counts["baseline"])
    if n < max(5, 3 * n_base):
        return None
    mine = s[s.model == worst]
    hit = mine[mine.border_ratio > 1]
    return (f"On ISIC test images, {method_label(worst)} gives the outer ring more than its area share of the map "
            f"(peripheral attention above 1) for {n} of {len(mine)} images (baseline: {n_base}). On those images it is "
            f"correct {100 * hit.correct.mean():.0f}% of the time, against {100 * mine.correct.mean():.0f}% on all of them.")


def gradcam_section(res, out) -> list[str]:
    md = ["### 4.4 Where do the models look? (Grad-CAM)", ""]
    if res.cam is None:
        return md + ["Grad-CAM outputs are not available.", ""]
    c = res.cam.set_index(["domain", "model"])
    meta = res.cam_meta
    if meta:
        folds = [str(f) for f in meta["pad_folds"]]  # written out: "[0, 1]" would look like a citation
        which = f"fold{'s' if len(folds) > 1 else ''} {listing(folds)}"
        models = f"seed-{res.analysis_seed} models" if res.multi_seed else "models"
        md += [f"PAD-UFES-20: {meta['n_pad']} images from {which}, each analysed by {models} that did not "
               f"train on its patients. ISIC test: {meta['n_isic']} random images.", ""]
    else:
        n = res.cam.groupby("domain")["n"].first().to_dict()
        md += [f"Images analysed: {n.get('isic', 0)} ISIC test and {n.get('pad', 0)} PAD-UFES-20.", ""]
    md += table(["domain", "model", "centre focus", "peripheral attention", "entropy", "overlap with baseline", "accuracy"],
                [["ISIC test" if d == "isic" else "PAD-UFES-20", method_label(mdl), f"{r.center_ratio:.2f}",
                  f"{r.border_ratio:.2f}", f"{r.entropy:.3f}", f"{r.iou_vs_base:.2f}", f"{r.accuracy:.2f}"]
                 for (d, mdl), r in c.iterrows()])
    lines = []
    if ("isic", "baseline") in c.index and ("pad", "baseline") in c.index:
        i, p = c.loc[("isic", "baseline")], c.loc[("pad", "baseline")]
        change = "falls" if p.center_ratio < i.center_ratio else "rises"
        lines.append(f"From dermoscopy to smartphone images the baseline's centre focus {change} from {i.center_ratio:.2f} to "
                     f"{p.center_ratio:.2f} and its peripheral attention changes from {i.border_ratio:.2f} to "
                     f"{p.border_ratio:.2f} ({p.border_ratio / i.border_ratio:.1f}×): on smartphone photos it relies more "
                     "on regions away from the centre, where the surrounding skin and background are."
                     if p.border_ratio > i.border_ratio else
                     f"From dermoscopy to smartphone images the baseline's centre focus {change} from {i.center_ratio:.2f} "
                     f"to {p.center_ratio:.2f}, and its peripheral attention does not increase "
                     f"({i.border_ratio:.2f} → {p.border_ratio:.2f}).")
        others = [m for d, m in c.index if d == "pad" and m != "baseline"]
        if others:
            parts = [f"{method_label(m)}: periphery {c.loc[('pad', m)].border_ratio:.2f}, centre "
                     f"{c.loc[('pad', m)].center_ratio:.2f}, overlap with the baseline {c.loc[('pad', m)].iou_vs_base:.2f}"
                     for m in others]
            lines.append(f"On PAD-UFES-20, compared with the baseline (periphery {p.border_ratio:.2f}, centre "
                         f"{p.center_ratio:.2f}): " + "; ".join(parts) + ".")
        pad = c.loc["pad"]
        centred, accurate = pad.center_ratio.idxmax(), pad.accuracy.idxmax()
        if centred != accurate:
            lines.append(f"The most centred model on smartphone images is {method_label(centred)}, but the most accurate on "
                         f"these images is {method_label(accurate)} ({pad.accuracy[accurate]:.2f} against "
                         f"{pad.accuracy[centred]:.2f}). Looking at the centre, where the lesion usually is, does not by "
                         "itself make a prediction correct.")
    if res.cam_correct is not None:
        bc = res.cam_correct[(res.cam_correct.domain == "pad") & (res.cam_correct.model == "baseline")].set_index("correct")
        if {True, False} <= set(bc.index):
            ok, bad = bc.loc[True], bc.loc[False]
            rel = "higher" if bad.border_ratio > ok.border_ratio else "not higher"
            lines.append(f"For the baseline on PAD-UFES-20, wrong predictions have {rel} peripheral attention than correct "
                         f"ones ({bad.border_ratio:.2f} vs {ok.border_ratio:.2f}; centre focus {bad.center_ratio:.2f} vs "
                         f"{ok.center_ratio:.2f}).")
    outliers = peripheral_outliers(res)
    if outliers:
        lines.append(outliers)
    md += [f"* {t}" for t in lines] + [""]
    if res.cam_notes:
        md += ["**Observations from the example figures** (written by hand for this set of results):", "",
               res.cam_notes, ""]
    md += ["These are descriptive proxies, not localisation accuracy: there are no lesion masks, the last feature map is "
           "only 7×7, and ISIC images with a black dermoscope surround may get less peripheral attention partly because "
           "there is nothing to look at there. Individual cases are shown in the example figures.", ""]
    md += figure(res, out, "gradcam/fig_cam_stats.png", "Grad-CAM statistics")
    md += figure(res, out, "gradcam/examples_pad.png", "Grad-CAM on PAD-UFES-20 smartphone images")
    md += figure(res, out, "gradcam/examples_isic.png", "Grad-CAM on ISIC 2019 dermoscopic images")
    return md


def feature_section(res, out) -> list[str]:
    if res.features is None:
        return []
    f = res.features
    md = ["### 4.5 Feature-space view", ""]
    if res.multi_seed:
        md += [f"Values are for the seed-{res.analysis_seed} models; ± is the standard deviation across the "
               "PAD-UFES-20 folds.", ""]
    md += table(["model", "domain-classifier accuracy", "proxy A-distance"],
                [[method_label(m), f"{r.domain_classifier_acc:.2f}",
                  f"{r.proxy_a_distance:.2f}" + (f" ± {r.proxy_a_distance_sd:.2f}"
                                                 if "proxy_a_distance_sd" in f.columns and not np.isnan(r.proxy_a_distance_sd)
                                                 else "")] for m, r in f.iterrows()])
    lowest = f.proxy_a_distance.idxmin()
    md += [f"A distance of 2 means a linear classifier separates the domains perfectly. {method_label(lowest)} gives the "
           f"most similar feature distributions ({f.proxy_a_distance[lowest]:.2f}). Similar distributions alone do not "
           "imply good target accuracy; compare with the table in 4.2.", ""]
    md += figure(res, out, "features/fig_tsne_domains.png", "t-SNE of pooled features, ISIC test vs PAD-UFES-20")
    return md


def discussion(res, fx) -> list[str]:
    m = res.main_methods
    ga = fx["gap_ba"]
    md = ["## 5. Discussion", "",
          f"**The gap is large.** Losing {ga.gap_abs:.3f} balanced accuracy ({ga.gap_rel_pct:.0f}% of the in-domain value) "
          "shows that dermoscopy results do not carry over to smartphone photos. The number mixes several things: the "
          "appearance of the images, a different patient population and diagnostic process, and the imperfect match of "
          "the labels. The very different class frequencies also affect accuracy and macro-F1; balanced accuracy averages "
          "per-class recall, which the class mix of the test set does not change."]
    base = fx["ft_base"]
    zero = [r for r in ("smartphone_aug", "dann") if r in m.index]
    small = [k for k in K_SIZES if k in base]
    if zero and small:
        best_zero = max(zero, key=lambda r: m.loc[r, "ba"])
        best_k = max(small, key=lambda k: base[k].ba)
        reached = f"{f3(base[small[0]].ba)} with k={small[0]}"
        if best_k != small[0]:
            reached += f" and {f3(base[best_k].ba)} with k={best_k}"
        text = (f"Fine-tuning the baseline reached {reached}, compared with {f3(m.loc[best_zero, 'ba'])} for the best "
                f"method without target labels ({method_label(best_zero)}).")
        if "all" in base and base["all"].ba > base[best_k].ba:
            n = res.mean_cfg("ft_baseline_kall", "n_labeled")
            text += (f" With every labeled image of the training folds{f' (≈{n:.0f})' if n else ''} it reached "
                     f"{f3(base['all'].ba)}.")
        clear = None
        if best_zero == "smartphone_aug":
            clear = clearly_above(res, "ft_baseline_k{}", small, "smartphone_aug")
            if clear is not None:
                basis = ("paired 95% intervals above zero and a gain with every seed" if res.multi_seed
                         else "paired 95% intervals")
                if len(clear) == len(small):
                    text += f" It was clearly better than augmentation alone for every small subset ({basis})."
                elif clear:
                    text += (f" Among the small subsets it was clearly better than augmentation alone ({criterion(res)}) "
                             f"only for {listing([k_label(k) for k in clear])}.")
                else:
                    text += f" No small subset made it clearly better than augmentation alone ({basis})."
            start_aug = clearly_above(res, "ft_smartphone_aug_k{}", small, "smartphone_aug")
            if start_aug:
                text += (" Starting from the augmentation model, fine-tuning clearly improved on augmentation alone for "
                         f"{listing([k_label(k) for k in start_aug])}.")
        if base[best_k].ba - m.loc[best_zero, "ba"] > 0.05 and clear != []:
            md += ["", f"**Target labels matter most.** {text} A labeled sample from the deployment setting is worth "
                   "collecting."]
        else:
            md += ["", f"**Value of target labels.** {text}"]
    if "smartphone_aug" in m.index:
        a = m.loc["smartphone_aug"]
        keeps = a.isic_test_ba >= m.loc["baseline", "isic_test_ba"] - 0.02
        if a.d_ba_lo > 0:
            rest = (f"It closes only a small part of the gap ({a.gap_recovered_pct:.0f}%): hand-designed image operations "
                    "probably cannot imitate everything that differs between the two datasets."
                    if a.gap_recovered_pct < 40 else f"It recovers {a.gap_recovered_pct:.0f}% of the gap.")
            per_seed = res.seed_diffs("smartphone_aug", "baseline") if res.multi_seed else None
            if per_seed and max(per_seed) - min(per_seed) > 0.03:
                rest += f" The size of the gain depended on the seed ({seed_range(per_seed)})."
            mel_base, mel_aug = (float(res.per_class.loc[r, "MEL"]) for r in ("baseline", "smartphone_aug"))
            if mel_aug < mel_base - 0.05:
                rest += (f" On average it found fewer melanomas (recall {mel_base:.2f} → {mel_aug:.2f}), so on its own "
                         "it does not help with melanoma.")
            title = ("Augmentation is a cheap improvement." if res.every_seed("smartphone_aug", "baseline", 1)
                     else "Augmentation helped on average.")
            md += ["", f"**{title}** It needs no target data"
                   + (", keeps the dermoscopy performance" if keeps else " but costs some dermoscopy performance")
                   + f" and improved smartphone balanced accuracy by {a.d_ba:.3f}. {rest}"]
        else:
            md += ["", "**Augmentation alone did not give a clear gain** on smartphone images "
                   f"({signed(a.d_ba)} {ci(a.d_ba_lo, a.d_ba_hi)})."]
    if "dann" in m.index:
        d = m.loc["dann"]
        if d.d_ba_lo > 0:
            md += ["", "**Unsupervised adaptation helped** without any target labels, but compare its gain with the "
                   "supervised methods above."]
        else:
            result = "did not help here" if d.d_ba_hi < 0 else "did not clearly help here"
            md += ["", f"**Unsupervised adaptation {result}.** Marginal adversarial alignment is best suited to domains "
                   f"with similar class proportions {res.cite('invariant_limits')}, which is far from true here. "
                   f"Class-conditional {res.cite('cdan')} or prior-aware {res.cite('label_shift')} "
                   "adaptation would be the natural next step. This conclusion holds for the tested settings only (see "
                   "Limitations)."]
    ft_runs = [r for r in m.index if r.startswith("ft_")]
    if ft_runs and (m.loc[ft_runs, "isic_test_ba"] < m.loc["baseline", "isic_test_ba"] - 0.02).all():
        md += ["", "**Trade-off with the source domain.** Every fine-tuned model loses accuracy on dermoscopy. If one model "
               "had to serve both kinds of images, source images should be mixed into the fine-tuning batches, or a "
               "separate model used per modality."]
    top = m.ba.idxmax()
    mel = res.per_class.loc[m.index, "MEL"].astype(float)
    best_mel = mel.idxmax()
    md += ["", f"**Not ready for clinical use.** The highest balanced accuracy on smartphone images was "
           f"{m.loc[top, 'ba']:.3f} ({method_label(top)}), and even the model that finds the most melanomas "
           f"({method_label(best_mel)}) misses about {100 * (1 - mel[best_mel]):.0f}% of them."]
    return md + [""]


def limitations(res) -> list[str]:
    items = []
    if len(res.seeds) == 1:
        items.append(f"One training seed ({res.seeds[0]}). The intervals reflect which test images were sampled, not the "
                     "variation between training runs; small differences between methods should not be over-interpreted.")
    else:
        sd = res.main_methods["ba_sd"].dropna()
        spread = (f" Across seeds, a method's balanced accuracy on PAD-UFES-20 had a standard deviation of "
                  f"{sd.median():.3f} (median over the methods) and at most {sd.max():.3f} "
                  f"({method_label(sd.idxmax())})." if len(sd) else "")
        items.append(f"{len(res.seeds)} training seeds.{spread} The bootstrap intervals describe which test images were "
                     "sampled and do not include this variation. Grad-CAM and the feature-space analysis use the "
                     f"seed-{res.analysis_seed} models only.")
    base = res.of("baseline")
    note = ""
    if base and (base[0].path / "history.csv").exists():
        h = pd.read_csv(base[0].path / "history.csv")
        note = (f" During baseline training the loss fell to {h.train_loss.iloc[-1]:.2f} while ISIC validation balanced "
                f"accuracy stayed between {h.isic_val_ba.min():.2f} and {h.isic_val_ba.max():.2f}, a sign of over-fitting.")
    items.append("Hyperparameters (learning rates, epochs, augmentation strength, λ) were fixed in advance and not tuned." + note)
    items.append("ISIC has no patient identifiers: grouping is by lesion, so two lesions of one patient may fall into "
                 "different splits.")
    items.append("PAD-UFES-20 contains only 52 melanomas; MEL recall has wide intervals.")
    items.append("The shared label space is approximate (BKL vs SEK), and only 58.4% of the PAD-UFES-20 lesions are "
                 f"biopsy-proven, although all of its skin cancers are {res.cite('padufes20')}.")
    items.append("In-domain and cross-domain numbers come from different test sets with different class mixes.")
    if res.pairs is not None:
        items.append("Several paired comparisons are reported and their intervals are not adjusted for multiple "
                     "comparisons.")
    variants = [r for r in res.sensitivity if not r.startswith("dann_smartphone_aug")]
    if not variants and "dann" in res.methods.index:
        items.append("DANN was run with one pre-specified λ; a sensitivity analysis over λ is left as future work.")
    elif variants:
        used = sorted({s for r in variants for s in res.seeds_of(r)})
        count = "two" if len(variants) == 1 else str(len(variants) + 1)
        which = "the second one" if len(variants) == 1 else "the added ones"
        only = f" ({which} with {seed_text(used)} only)" if used != res.seeds else ""
        items.append(f"DANN was checked at {count} values of λ{only}; this is not a search over λ.")
    if res.deploy and res.deploy.get("evaluation"):
        items.append("The mobile model uses the recipe with the best cross-validation score, so that score is a slightly "
                     "optimistic estimate of its performance.")
    items.append("Grad-CAM measures are descriptive (no lesion masks).")
    return ["## 6. Limitations", "", *[f"* {t}" for t in items], ""]


GATE_ROWS = (  # source in gate_report.json, what it is, should the gate accept it?
    ("pad", "lesions, smartphone photos (PAD-UFES-20)", True),
    ("milk_clinical", "lesions, clinical close-ups (MILK10k)", True),
    ("milk_dermoscopy", "lesions, dermoscopy (MILK10k)", True),
    ("hand", "whole hands", False),
    ("hand_patch", "skin patches of hands", False),
    ("face", "faces", False),
    ("face_patch", "skin patches of faces", False),
    ("skin_patch", "skin next to a mole (corner crops)", False),
    ("object", "everyday photos (COCO)", False),
    ("imagenette", "Imagenette, never used in training", False),
    ("flowers", "flower photos, never used in training", False),
)


def gate_section(res) -> list[str]:
    g, rep = res.gate, res.gate_report
    if not g or not rep:
        return []
    test, summary = rep["test"], g["summary"]
    n_train = sum(c["train"] for c in rep["counts"].values())
    md = ["### 7.1 Lesion gate", "",
          "The classifier always answers with one of its six classes, even for a photo of a car or of a healthy hand. The "
          f"app therefore runs a second, separate network first: a MobileNetV3-Small {res.cite('mobilenetv3')}, started "
          "from ImageNet weights, that only decides whether the photo is a close-up of a skin lesion. The classifier runs "
          f"only if it says yes. The gate was trained for {g['epochs']} epochs on {n_train} images, half of every batch "
          f"being lesion photos (PAD-UFES-20 {res.cite('padufes20')} and MILK10k {res.cite('milk10k')}) and half other "
          f"pictures: COCO photos {res.cite('coco')}, hands {res.cite('hands11k')}, faces {res.cite('fairface')}, skin "
          "patches of both, and corner crops of mole photos. Splits are by patient, lesion or person (70/10/20). A photo "
          f"is accepted if the lesion probability is at least {g['threshold']:.2f}; the threshold is chosen on the "
          f"validation part so that every lesion source keeps at least {100 * g['target_accept']:.0f}% of its photos, "
          "and is never set above 0.5.", ""]
    rows = [[label, str(test[s]["n"]), "accept" if keep else "reject",
             f"{100 * (test[s]['accepted'] if keep else 1 - test[s]['accepted']):.1f}%"]
            for s, label, keep in GATE_ROWS if s in test]
    md += table(["test photos", "n", "right answer", "answered right"], rows)
    text = (f"In total {100 * summary['lesion_accepted']:.1f}% of the lesion photos were accepted, and "
            f"{100 * summary['healthy_skin_rejected']:.1f}% of the healthy-skin pictures and "
            f"{100 * summary['objects_rejected']:.1f}% of the everyday photos were rejected.")
    if res.energy:
        old = res.energy["calibration"]["energy"]["ood"]
        text += (" Before the gate, the app used an energy-score threshold on the classifier's logits "
                 f"{res.cite('energy')}. On the same two never-seen sets it rejected "
                 f"{100 * (1 - old['imagenette']['accepted']):.0f}% (Imagenette) and "
                 f"{100 * (1 - old['flowers']['accepted']):.0f}% (flowers) of the photos, against "
                 f"{100 * (1 - test['imagenette']['accepted']):.1f}% and {100 * (1 - test['flowers']['accepted']):.1f}% "
                 "for the gate. It remains only as a fallback for builds without a gate.")
    return md + [text, "",
                 "**What these numbers do not show.** Training and test pictures come from the same few collections, so "
                 "part of this near-perfect separation may rest on how the collections differ (camera, lighting, "
                 "background) rather than on the lesion. There is no independent set of phone photos of healthy skin, so "
                 "the rate for a user's own hand or face is not measured. Skin conditions outside the six classes (for "
                 "example eczema or acne) were not tested; they will probably pass and receive one of the six labels. A "
                 "rejection does not mean that the skin is healthy.", ""]


def app_section(res) -> list[str]:
    shows = ("The user takes or picks a photo; if the lesion gate (7.1) accepts it, the app shows"
             if res.gate and res.gate_report else "The user takes or picks a photo and sees")
    md = ["## 7. Mobile application", "",
          "A small Flutter app for Android (folder `mobile/`) runs the exported model on the phone with ONNX Runtime; no "
          f"image leaves the device. {shows} the probability of each of the six classes "
          f"and the class activation map {res.cite('cam')} of the predicted class (for this architecture identical to "
          f"Grad-CAM {res.cite('gradcam')}). The app "
          "repeats the training preprocessing, including Pillow's antialiased bicubic resize, and can verify at run time "
          "that the model on the phone reproduces the outputs computed in Python. It is a research prototype for testing "
          "the model, **not a medical device**.", ""]
    d = res.deploy
    if d and d.get("evaluation"):
        e = d["evaluation"]
        mel = e["recall"]["MEL"]
        text = (f"Deployed recipe: **{d['recipe_label']}**, trained on labeled images from all PAD-UFES-20 patients. Its "
                f"cross-validated performance: balanced accuracy {e['balanced_accuracy']:.3f} "
                f"{ci(*e['balanced_accuracy_ci95'])}, melanoma recall {mel:.2f}, so it misses about "
                f"{100 * (1 - mel):.0f}% of melanomas.")
        recalls = res.per_class.loc[res.main_methods.index, "MEL"].astype(float)
        other = recalls.idxmax()
        if recalls[other] > mel + 0.05:
            text += (f" {method_label(other)} found more melanomas (recall {recalls[other]:.2f}) at a balanced accuracy "
                     f"of {res.methods.loc[other, 'ba']:.3f}; a different recipe can be deployed with `--deploy_run`.")
        if res.multi_seed and res.deploy_cfg and "seed" in res.deploy_cfg:
            text += (f" These are means over the seeds; the model in the app was trained with seed "
                     f"{res.deploy_cfg['seed']}.")
        md += [text, ""]
    return md + gate_section(res)


def conclusion(res, fx) -> list[str]:
    ga, m = fx["gap_ba"], res.main_methods
    s = (f"A dermoscopy-trained classifier lost {ga.gap_abs:.3f} balanced accuracy on smartphone images "
         f"({f3(ga.in_domain)} → {f3(ga.cross_domain)}).")
    gains = [r for r in m.index if r != "baseline" and m.loc[r, "d_ba_lo"] > 0 and res.every_seed(r, "baseline", 1)]
    losses = [r for r in m.index if r != "baseline" and m.loc[r, "d_ba_hi"] < 0 and res.every_seed(r, "baseline", -1)]
    if fx["best"]:
        best = m.loc[fx["best"]]
        s += (f" Among the methods that use at most a small labeled target subset, {method_label(fx['best'])} recovered "
              f"the most ({best.gap_recovered_pct:.0f}% of the gap).")
        full = full_pool_best(res, best.ba)
        if full:
            s += (f" Fine-tuning on every labeled pool image{full[1]} recovered more "
                  f"({m.loc[full[0], 'gap_recovered_pct']:.0f}%).")
    if "dann" in m.index:
        d = res.methods.loc["dann"]
        variants = [r for r in res.sensitivity if not r.startswith("dann_smartphone_aug")]
        differs = any(against(res.methods.loc[r, "d_ba_lo"], res.methods.loc[r, "d_ba_hi"]) !=
                      against(d.d_ba_lo, d.d_ba_hi) for r in variants)
        s += (" With the pre-specified λ, DANN" if differs else " DANN") + (
            " improved on the baseline without target labels" if "dann" in gains else
            " performed worse than the baseline" if "dann" in losses else
            " did not clearly improve on the baseline")
        s += " (another tested λ gave a different result, see 4.3)." if differs else "."
    s += (f" Overall, {len(gains)} of {len(m) - 1} adapted methods were clearly better than the baseline"
          + (f" and {len(losses)} clearly worse" if losses else "")
          + (" (95% interval and every seed)" if res.multi_seed else ""))
    top = m.ba.idxmax()
    r = m.loc[top]
    if r.ba >= ga.in_domain:
        s += "."
    elif r.ba_hi >= ga.in_domain:
        s += (f"; none exceeds the in-domain value of {f3(ga.in_domain)}, but the interval of the highest one, "
              f"{method_label(top)} ({f3(r.ba)} {ci(r.ba_lo, r.ba_hi)}), includes it. The two are measured on different "
              "images.")
    else:
        s += "; none reaches the in-domain level."
    return ["## 8. Conclusion", "", s, ""]


def reproduce(res) -> list[str]:
    seeds = " ".join(map(str, res.seeds))
    commands = ["python -m domainshift.prepare --isic_root <isic> --pad_root <pad> --out_dir prep",
                f"python -m domainshift.pipeline --prep_dir prep --runs_dir runs --seeds {seeds}"]
    for run in res.sensitivity:
        base = "dann_smartphone_aug" if run.startswith("dann_smartphone_aug") else "dann"
        variant = "" if base == "dann" else f" --dann_variants {base}"
        commands.append(f"python -m domainshift.pipeline --prep_dir prep --runs_dir runs --stages dann{variant} "
                        f"--dann_lambda {lambda_of(res, run)} --dann_tag {run[len(base):]} "
                        f"--seeds {' '.join(map(str, res.seeds_of(run)))}")
    if res.sensitivity:
        commands.append(f"python -m domainshift.pipeline --prep_dir prep --runs_dir runs --seeds {seeds} "
                        "--stages report gradcam features writeup")
    commands.append(f"python -m domainshift.pipeline --prep_dir prep --runs_dir runs --seeds {seeds} "
                    "--stages deploy export writeup")
    gate = (["The app's lesion gate (7.1) is trained separately with `colab_gate.ipynb`, which runs "
             "`python -m domainshift.gate`.", ""] if res.gate else [])
    return ["## 9. Reproducibility", "",
            "All experiments run from `colab_pipeline.ipynb` (Google Colab with a GPU), or from the command line:", "",
            "```bash", *commands, "```", "", *gate]


def build(res: Results, out: Path) -> str:
    res.cite = Citations()
    fx = facts(res)
    md = ["# Measuring and Reducing Domain Shift in Deep Learning–Based Multi-Class Skin Lesion Classification", "",
          f"*Generated by `python -m domainshift.writeup` from the result files; training seed(s): "
          f"{', '.join(map(str, res.seeds))}.*", ""]
    if res.outdated:
        families = sorted({re.sub(r"_fold\d+$", "", r) for r in res.outdated})
        md += ["> **Preliminary version.** The following runs were made with an earlier version of the pipeline and must be "
               "re-trained before these results are final: " + ", ".join(f"`{f}`" for f in families) + ". The affected "
               "rows are DANN (source/target padding differed), smartphone augmentation and the fine-tuning runs that "
               "start from it (the black dermoscope surround was only partly removed) and the 'all' fine-tuning runs "
               "(under-trained).", ""]
    md += abstract(res, fx) + introduction() + data_section(res) + methods_section(res, out)
    md += gap_section(res, fx, out) + comparison_section(res, fx, out) + dann_section(res, fx, out)
    md += gradcam_section(res, out) + feature_section(res, out)
    md += discussion(res, fx) + limitations(res) + app_section(res) + conclusion(res, fx) + reproduce(res)
    md += res.cite.section()  # last, after every citation has been numbered
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--out", default=None, help="output Markdown file (default: <runs_dir>/report/REPORT.md)")
    args = ap.parse_args(argv)
    res = Results(args.runs_dir)
    out = Path(args.out) if args.out else Path(args.runs_dir) / "report" / "REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build(res, out.resolve()).encode("utf-8"))  # LF line endings on every OS
    print(f"report written to {out}" + (f" (preliminary: {len(res.outdated)} outdated runs)" if res.outdated else ""))


if __name__ == "__main__":
    main()
