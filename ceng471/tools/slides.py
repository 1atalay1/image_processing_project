"""Build the course presentation, ceng471/presentation/CENG471_Presentation.pptx.

    python ceng471/tools/slides.py [--preview FOLDER]

The numbers are read from the result files and the names from ceng471/team.json. The slides are drawn by PowerPoint
itself (build_slides.ps1), so this needs Windows with Microsoft PowerPoint and Excel, plus NumPy, pandas, scikit-learn
and Pillow. ``--preview`` also saves every slide as a PNG.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from common import CENG, CLASSES, FIGURES, RESULT, example_panel, example_rows, facts, table, team  # noqa: E402
from report_results import discriminator_accuracy, predicted_share  # noqa: E402

OUT = CENG / "presentation" / "CENG471_Presentation.pptx"
THEME = {"colors": {"dk1": "1F2328", "lt1": "FFFFFF", "dk2": "12343B", "lt2": "EEF3F4", "accent1": "0F7C8C",
                    "accent2": "E4572E", "accent3": "6A4C93", "accent4": "2A9D5C", "accent5": "E9A23B",
                    "accent6": "8B8C89"}, "head": "Cambria", "body": "Calibri"}


# ------------------------------------------------------------------------------------------ elements
def text(x, y, w, h, body, size=16, color="dk1", bold=False, italic=False, align="left", space=4, bullets=False,
         anchor="top", font=None):
    return {"type": "text", "x": x, "y": y, "w": w, "h": h, "text": body, "size": size, "color": color, "bold": bold,
            "italic": italic, "align": align, "space": space, "bullets": bullets, "anchor": anchor, "font": font}


def box(x, y, w, h, body="", fill="lt2", line=None, size=14, color="dk1", bold=False, align="center", shape="round",
        anchor="middle", space=0, font=None):
    return {"type": "box", "shape": shape, "x": x, "y": y, "w": w, "h": h, "text": body, "fill": fill, "line": line,
            "size": size, "color": color, "bold": bold, "italic": False, "align": align, "anchor": anchor,
            "space": space, "font": font}


def arrow(x1, y1, x2, y2, color="accent6"):
    return {"type": "arrow", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "color": color}


def picture(path, x, y, w=None, h=None, alt=""):
    """An image; the side that is not given follows from its proportions."""
    width, height = Image.open(path).size
    if w is None:
        w = h * width / height
    if h is None:
        h = w * height / width
    return {"type": "image", "path": str(path), "x": x, "y": y, "w": round(w, 1), "h": round(h, 1), "alt": alt}


def grid(x, y, w, rows, widths, size=13, rowh=26):
    return {"type": "table", "x": x, "y": y, "w": w, "rows": rows, "widths": widths, "size": size, "rowh": rowh}


def chart(kind, x, y, w, h, categories, series, legend=False, size=12, top=1.0, reverse=False, colors=(), alt=""):
    """A native PowerPoint chart. ``series``: list of (name, values, label strings, theme colour)."""
    return {"type": "chart", "chart": kind, "x": x, "y": y, "w": w, "h": h, "categories": list(categories),
            "series": [{"name": n, "values": [float(v) for v in vs], "texts": list(ts), "color": c}
                       for n, vs, ts, c in series],
            "legend": legend, "labels": True, "size": size, "max": float(top), "reverse": reverse,
            "pointColors": list(colors), "alt": alt}


def callout(x, y, number, caption, colour):
    """A large number with a short explanation under it."""
    return [box(x, y, 230, 116, "", fill="lt2"),
            text(x + 10, y + 10, 210, 42, number, size=30, bold=True, color=colour, align="center", font="head"),
            text(x + 14, y + 58, 202, 52, caption, size=13, align="center")]


# ------------------------------------------------------------------------------------------ slides
class Deck:
    def __init__(self, names: dict):
        self.names = names
        self.slides: list[dict] = []
        self.sections: list[dict] = []
        self.seconds = {1: 0.0, 2: 0.0}

    def section(self, name: str):
        self.sections.append({"first": len(self.slides) + 1, "name": name})

    def add(self, title: str, who: int, seconds: int, notes: str, elements: list, **extra):
        """``who``: 1 or 2 for the speaker, 0 for both."""
        speaker = self.names.get(who, "Both")
        for k in (1, 2):
            self.seconds[k] += seconds if who == k else seconds / 2 if who == 0 else 0
        if extra.get("layout") != "title":
            colour = {0: "dk2", 1: "accent1", 2: "accent3"}[who]
            elements = [box(816, 35, 114, 26, speaker, fill=colour, color="lt1", size=11, bold=True)] + elements
        self.slides.append({"title": title, "elements": elements, "dark": False, "layout": "content",
                            "notes": f"[{speaker} – about {seconds} s]\n{notes}", **extra})

    def spec(self) -> dict:
        return {"theme": THEME, "slides": self.slides, "sections": self.sections}


def member_names(t: dict) -> dict:
    return {i: (m["role"] if str(m["name"]).startswith("[") else m["name"]) for i, m in enumerate(t["members"], 1)}


def assets(tmp: Path) -> dict:
    """Crops of the result figures used on the slides."""
    out = {}
    for name, figure, row in (("isic_mel", "examples_isic.png", 0), ("isic_nv", "examples_isic.png", 1),
                              ("pad_mel", "examples_pad.png", 9), ("pad_nv", "examples_pad.png", 0)):
        out[name] = tmp / f"{name}.png"
        example_panel(figure, row).resize((462, 462), Image.LANCZOS).save(out[name])
    out["cam"] = tmp / "cam.png"
    example_rows("examples_pad.png", [0, 8, 9]).save(out["cam"])
    tsne = Image.open(RESULT / "features" / "fig_tsne_domains.png").convert("RGB")
    step = tsne.width // 5
    for name, i in (("tsne_base", 0), ("tsne_dann", 4)):
        out[name] = tmp / f"{name}.png"
        tsne.crop((i * step, 0, (i + 1) * step, tsne.height)).save(out[name])
    zone = Image.open(FIGURES / "fig_resampling.png").convert("RGB")
    for name, left in (("zone_plain", 421), ("zone_aa", 1247)):
        out[name] = tmp / f"{name}.png"
        zone.crop((left, 0, left + 413, zone.height)).save(out[name])
    return out


def build(deck: Deck, f, t: dict, a: dict):
    m = f.methods
    base, aug, dann = m.loc["baseline"], m.loc["smartphone_aug"], m.loc["dann"]
    full, k50 = m.loc["ft_smartphone_aug_kall"], m.loc["ft_smartphone_aug_k50"]
    gap = f.gap.loc["Balanced accuracy"]
    isic, pad = f.data["isic"], f.data["pad"]
    isic_n = {c: sum(isic["counts"][c]) for c in CLASSES}
    pad_n = {c: sum(pad["counts"][c]) for c in CLASSES}
    isic_share = {c: isic_n[c] / isic["n_images"] for c in CLASSES}
    pad_share = {c: pad_n[c] / pad["n_images"] for c in CLASSES}
    test_n = {c: isic["counts"][c][2] for c in CLASSES}
    names = deck.names

    # 1 ------------------------------------------------------------------------------------ title
    deck.section("Problem")
    people = "   ·   ".join(f"{names[i]} ({mm['id']})" if not str(mm["id"]).startswith("[") else names[i]
                            for i, mm in enumerate(t["members"], 1))
    elements = []
    for i, key in enumerate(("isic_mel", "isic_nv", "pad_mel", "pad_nv")):
        x = 60 + i * 138 + (30 if i >= 2 else 0)
        elements.append(picture(a[key], x, 318, w=126, alt=f"{'dermoscopy' if i < 2 else 'smartphone'} lesion"))
    elements += [
        text(60, 450, 264, 20, "dermoscopy", size=13, color="lt2", align="center"),
        text(366, 450, 264, 20, "smartphone", size=13, color="lt2", align="center"),
        text(60, 506, 700, 18, "Images: ISIC 2019 (CC BY-NC 4.0) and PAD-UFES-20 (CC BY 4.0)", size=10, color="accent6"),
    ]
    deck.add("Skin lesion classificationwhen the photo comes from a phone", 1, 15,
             "Good morning. We study what happens when a skin-lesion classifier that learned from dermoscopy "
             "images is given ordinary phone photos, and we built an Android app around the result.",
             elements, layout="title", dark=True,
             subtitle=["Measuring and reducing the domain shift from dermoscopy to smartphone images",
                       f"{t['course']}  ·  {t['semester']}  ·  Group {t['group']}", people])

    # 2 ------------------------------------------------------------------------------------ problem
    deck.add("A model that is good on dermoscopy can fail on a phone", 1, 40,
             "Same kind of disease, very different pictures. A dermatoscope magnifies the skin and lights it evenly. "
             "A phone photo has any distance, any light, hair and background. This difference between training data "
             "and test data is called domain shift. The input of our system is one photo; the output is either six "
             "class probabilities with a heatmap, or the message that no lesion was found.",
             [picture(a["isic_mel"], 40, 100, w=196, alt="melanoma, dermoscopy"),
              picture(a["pad_mel"], 248, 100, w=196, alt="melanoma, smartphone"),
              text(40, 302, 196, 40, ["**Dermoscopy** (source)", "special lens, even light"], size=13, align="center",
                   space=0),
              text(248, 302, 196, 40, ["**Smartphone** (target)", "any light, distance, background"], size=13,
                   align="center", space=0),
              box(40, 364, 404, 112, ["**Domain shift:** the pictures met at test time differ from the pictures the "
                                      "model learned from.", "Both examples are melanomas."], size=15, align="left",
                  space=6),
              grid(470, 100, 450, [
                  ["Aspect", "In this project"],
                  ["Input", "one colour photo of a skin spot"],
                  ["Output", "6 class probabilities + heatmap, or “no skin lesion found”"],
                  ["Stages", "resize → lesion gate → CNN → class activation map"],
                  ["Constraints", "runs offline on Android; test patients never seen in training"],
                  ["Success", "gap measured with 95% intervals; a method that reduces it; phone output = Python "
                              "output; non-lesion photos rejected"],
                  ["Not", "a medical device: a research prototype"],
              ], [0.2, 0.8], size=14, rowh=44)])

    # 3 ------------------------------------------------------------------------------------ questions
    deck.add("Six research questions, two people", 1, 35,
             f"These are the questions we measured. I cover data, baseline, evaluation, the lesion gate and the "
             f"robustness test; {names[2]} covers the adaptation methods, Grad-CAM and the app. We both worked on "
             f"code and experiments, and we both do the demo.",
             [grid(40, 98, 880, [
                 ["", "Question", "Presented by"],
                 ["RQ1", "How much is lost from dermoscopy to phone photos?", names[1]],
                 ["RQ2", "How much does phone-style augmentation recover, with no phone data?", names[2]],
                 ["RQ3", "How much do a few labelled phone photos help?", names[2]],
                 ["RQ4", "Does unsupervised adversarial adaptation (DANN) help?", names[2]],
                 ["RQ5", "Where do the models look? (Grad-CAM)", names[2]],
                 ["RQ6", "Can non-lesion photos be rejected, and which image problems hurt?", names[1]],
             ], [0.08, 0.74, 0.18], size=14, rowh=29),
              box(40, 326, 430, 156, [
                  f"**{names[1]}**",
                  "Dataset preparation, label harmonisation, patient-level splits, baseline CNN, evaluation and "
                  "in-domain results.",
                  "Also: confidence intervals, pipeline, phone preprocessing, lesion gate, robustness and cost."],
                  fill="lt2", line="accent1", size=13, align="left", anchor="top", space=5),
              box(490, 326, 430, 156, [
                  f"**{names[2]}**",
                  "Smartphone-style augmentation, fine-tuning, DANN, cross-domain results, Grad-CAM.",
                  "Also: feature-space analysis, model export, Android app, rejection of unrelated photos, APK, "
                  "device tests and user guide."],
                  fill="lt2", line="accent3", size=13, align="left", anchor="top", space=5)])

    # 4 ------------------------------------------------------------------------------------ related work
    cards = [
        ("Esteva et al., 2017", "One CNN matched 21 dermatologists on biopsy-proven tasks (129,450 images).",
         "Start from ImageNet weights."),
        ("Gessert et al., 2020", "ISIC 2019 winner, an EfficientNet ensemble: balanced accuracy 74.2% in "
                                 "cross-validation, 63.6% on the test set.", "One EfficientNet-B0 fits a phone."),
        ("Daneshjou et al., 2022", "Dermatology AI lost 27–36% ROC-AUC on diverse clinical images; fine-tuning closed "
                                   "the gap.", "Test on another domain."),
        ("Ganin et al., 2015–16", "DANN: a gradient-reversal layer learns features that do not reveal the domain, "
                                  "without target labels.", "Our unsupervised method."),
        ("Zhao et al., 2019", "If the class mix differs, domain-invariant features need not give low target error.",
         "Watch the class mix."),
        ("Freeman et al., 2020", "Review of skin-cancer phone apps: they cannot be relied on to detect all cancers.",
         "Call ours a prototype."),
    ]
    elements = []
    for i, (who, finding, use) in enumerate(cards):
        x, y = 40 + (i % 3) * 298, 98 + (i // 3) * 200
        elements += [box(x, y, 284, 186, "", fill="lt2"),
                     text(x + 14, y + 12, 256, 22, who, size=16, bold=True, color="accent1", font="head"),
                     text(x + 14, y + 42, 256, 92, finding, size=14),
                     text(x + 14, y + 144, 256, 36, "→ " + use, size=13, italic=True, color="accent2")]
    deck.add("What earlier work told us", 2, 40,
             "Transfer learning works for skin images, but accuracy often drops on a new source. DANN is the classic "
             "way to adapt without labels, and theory warns that it can fail when the class mix differs, which "
             "became important for us. Reviews of consumer apps are a reason to be careful with any claim.",
             elements)

    # 5 ------------------------------------------------------------------------------------ datasets
    deck.section("Data and baseline")
    top = max(max(isic_share.values()), max(pad_share.values())) * 1.15
    deck.add("Two public datasets with very different class mixes", 1, 35,
             f"ISIC 2019 gives dermoscopy images, PAD-UFES-20 gives phone photos from Brazil. We kept the six classes "
             f"they share. Note the mix: nevi are {isic_share['NV']:.0%} of ISIC but {pad_share['NV']:.0%} of PAD, "
             f"while BCC and AK dominate PAD. This matters later for DANN.",
             [chart("column", 30, 96, 560, 380, CLASSES,
                    [("ISIC 2019 (dermoscopy)", [isic_share[c] for c in CLASSES],
                      [f"{isic_share[c]:.0%}" for c in CLASSES], "accent1"),
                     ("PAD-UFES-20 (smartphone)", [pad_share[c] for c in CLASSES],
                      [f"{pad_share[c]:.0%}" for c in CLASSES], "accent2")],
                    legend=True, size=13, top=top, alt="share of each class in the two datasets"),
              grid(610, 104, 310, [
                  ["", "ISIC 2019", "PAD-UFES-20"],
                  ["Images", f"{isic['n_images']:,}", f"{pad['n_images']:,}"],
                  ["Groups", f"{isic['n_groups']:,} lesions", f"{pad['n_groups']:,} patients"],
                  ["Camera", "dermatoscope", "smartphone"],
                  ["Licence", "CC BY-NC 4.0", "CC BY 4.0"],
              ], [0.24, 0.38, 0.38], size=13, rowh=30),
              text(610, 286, 310, 20, "**Labels made equal**", size=15),
              text(610, 312, 310, 160, ["ACK → AK, NEV → NV, SEK → BKL", "DF, VASC and UNK removed from ISIC",
                                        "AK actinic keratosis · BCC basal cell carcinoma · MEL melanoma · NV nevus · "
                                        "SCC squamous cell carcinoma · BKL benign keratosis"],
                   size=13, space=8, bullets=True)])

    # 6 ------------------------------------------------------------------------------------ preprocessing
    steps = ["Photo, any size", "Turn upright (EXIF)", "Centre square", "Anti-aliased bicubic to 256×256",
             "Bilinear to 224×224, normalise", "CNN"]
    elements = []
    for i, label in enumerate(steps):
        x = 40 + i * 150
        elements.append(box(x, 98, 130, 58, label, fill="lt2", line="accent1", size=13))
        if i:
            elements.append(arrow(x - 20, 127, x, 127))
    res = f.resampling
    elements += [
        picture(a["zone_plain"], 40, 180, h=262, alt="zone plate shrunk without anti-aliasing"),
        picture(a["zone_aa"], 268, 180, h=262, alt="zone plate shrunk with anti-aliasing"),
        text(40, 450, 445, 40, f"A pattern too fine for 256 pixels: without anti-aliasing false rings appear "
                               f"({res['bilinear, no anti-aliasing']:.2f}), with it they almost vanish "
                               f"({res['bicubic, anti-aliased']:.3f}).", size=12, color="accent6"),
        text(520, 190, 400, 24, "**No patient or lesion in two parts**", size=18, color="accent1"),
        text(520, 224, 400, 200, [
            "PAD-UFES-20: 5 stratified folds grouped by patient",
            "ISIC 2019: 70 / 10 / 20 train / validation / test grouped by lesion "
            f"({isic['images_without_lesion_id']:,} images without a lesion id are their own group)",
            "The code stops if a group appears twice",
            "Every image is decoded once into a 256×256 cache, so all runs see the same pixels"],
            size=15, space=9, bullets=True),
        box(520, 424, 400, 58, "The phone repeats the same resizing (Pillow’s filter ported to Dart).", fill="lt2",
            size=14),
    ]
    deck.add("Every image is prepared the same way, without leakage", 1, 40,
             "Shrinking a large photo without a low-pass filter creates aliasing: false patterns, shown here on a "
             "zone plate. We use Pillow's anti-aliased bicubic filter in training and ported the same filter to the "
             "phone. Splits are by patient or lesion, so the model is never tested on a person it has seen.",
             elements)

    # 7 ------------------------------------------------------------------------------------ baseline and metric
    always_nv = test_n["NV"] / sum(test_n.values())
    deck.add("Baseline: EfficientNet-B0, judged by balanced accuracy", 1, 30,
             "Plain accuracy is misleading with these class mixes: a program that always answers nevus gets more than "
             "half of the ISIC test set right. Balanced accuracy averages the recall of the six classes, so that "
             "program gets only one sixth. The intervals come from resampling whole patients or lesions.",
             [text(40, 100, 410, 24, "**The model**", size=18, color="accent1"),
              text(40, 132, 410, 260, [
                  f"EfficientNet-B0 with ImageNet weights, {f.bench['models']['classifier']['parameters'] / 1e6:.1f} M "
                  "parameters",
                  "Weighted cross-entropy (square root of inverse class frequency)",
                  "AdamW, learning rate 3·10⁻⁴, warm-up and cosine decay, 15 epochs",
                  "Best epoch chosen on the ISIC validation split",
                  "3 random seeds"], size=15, space=9, bullets=True),
              box(480, 100, 440, 222, "", fill="lt2"),
              text(496, 112, 408, 22, "A program that always answers “nevus”", size=15, align="center"),
              text(496, 142, 200, 70, f"{always_nv:.0%}", size=54, bold=True, color="accent6", align="center",
                   font="head"),
              text(704, 142, 200, 70, f"{1 / 6:.0%}", size=54, bold=True, color="accent1", align="center",
                   font="head"),
              text(496, 216, 200, 22, "accuracy", size=14, align="center"),
              text(704, 216, 200, 22, "balanced accuracy", size=14, align="center"),
              text(496, 258, 408, 50, "Balanced accuracy = average recall of the 6 classes (ISIC test split)", size=13,
                   color="accent6", align="center"),
              box(480, 340, 440, 100, ["**95% confidence intervals:** 1,000 bootstrap resamples of whole patients / "
                                       "lesions, averaged over the seeds; differences between methods are paired."],
                  fill=None, line="accent1", size=14)])

    # 8 ------------------------------------------------------------------------------------ the gap
    per_class = table("table_gap_per_class.csv")
    per_class = per_class[per_class.model == "Baseline (ISIC only)"].set_index("class").loc[list(CLASSES)]
    majority = max(pad_share, key=pad_share.get)
    acc = f.gap.loc["Accuracy"]
    deck.add("On phone photos the baseline loses almost half of its score", 1, 40,
             f"Balanced accuracy falls from {base.isic_test_ba:.2f} to {base.ba:.2f}. Plain accuracy is "
             f"{acc.cross_domain:.0%}, worse than always answering {majority}. The chart shows recall per class: "
             f"actinic keratosis and squamous cell carcinoma almost disappear.",
             [text(40, 106, 330, 60, f"{base.isic_test_ba:.3f} → {base.ba:.3f}", size=40, bold=True, color="accent2",
                   font="head", align="center"),
              text(40, 170, 330, 40, "balanced accuracy: ISIC test → PAD-UFES-20", size=14, align="center"),
              box(40, 222, 330, 66, f"Gap **{gap.gap_abs:.3f}**, 95% interval {gap.gap_lo:.3f} – {gap.gap_hi:.3f}",
                  fill="lt2", size=16),
              text(40, 308, 330, 150, [
                  f"Plain accuracy {acc.cross_domain:.0%}; always answering {majority} would give "
                  f"{pad_share[majority]:.0%}",
                  f"{predicted_share('baseline')[CLASSES.index('MEL')]:.0%} of phone photos are called melanoma "
                  f"(true: {pad_share['MEL']:.0%})"], size=15, space=10, bullets=True),
              text(400, 96, 520, 22, "Recall per class, baseline model", size=15, bold=True, align="center"),
              chart("column", 396, 118, 530, 364, CLASSES,
                    [("ISIC test", per_class.recall_in_domain,
                      [f"{v:.2f}" for v in per_class.recall_in_domain], "accent1"),
                     ("PAD-UFES-20", per_class.recall_cross_domain,
                      [f"{v:.2f}" for v in per_class.recall_cross_domain], "accent2")],
                    legend=True, size=13, top=1.0, alt="recall per class on both datasets")])

    # 9 ------------------------------------------------------------------------------------ augmentation, fine-tuning
    deck.section("Adaptation")
    deck.add("Imitate the phone, then fine-tune on a few real photos", 2, 50,
             "First idea: change the training images so that they look like phone photos. The black ring of the "
             "dermatoscope is found with morphological reconstruction from the border and filled with skin colour; "
             "then the lesion is framed more loosely and camera effects are added. Second idea: continue training on "
             "a small number of labelled phone photos. We always test on patients of the fifth fold.",
             [picture(FIGURES / "fig_augmentation_stages.png", 120, 90, w=720,
                      alt="six stages of the smartphone augmentation on two dermoscopy images"),
              box(40, 372, 286, 118, ["**Augmentation**, no phone data",
                                      "surround removal, wider framing, colour cast, uneven light, glare, blur, low "
                                      "resolution, noise, JPEG"], fill="lt2", size=13, anchor="top", space=5),
              box(337, 372, 286, 118, ["**Fine-tuning**",
                                       "5, 10, 20, 50 labelled phone images per class, or all of 4 folds; learning "
                                       "rate 5·10⁻⁵, 10 epochs"], fill="lt2", size=13, anchor="top", space=5),
              box(634, 372, 286, 118, ["**Fair test**",
                                       "5-fold rotation over patients: every phone image is scored by a model that "
                                       "never saw that patient"], fill="lt2", size=13, anchor="top", space=5)])

    # 10 ----------------------------------------------------------------------------------- DANN
    deck.add("DANN: learn features that hide which camera was used", 2, 30,
             "DANN trains two heads. The label classifier learns the diagnosis from dermoscopy images. The domain "
             "discriminator tries to say whether features come from dermoscopy or from a phone. Between them the "
             "gradient-reversal layer flips the sign of the gradient, so the feature extractor learns to confuse the "
             "discriminator. No phone labels are used.",
             [box(40, 150, 170, 58, "Dermoscopy images (labelled)", fill="lt2", line="accent1"),
              box(40, 240, 170, 58, "Phone images (no labels)", fill="lt2", line="accent2"),
              box(268, 180, 190, 88, ["**Feature extractor**", "EfficientNet-B0"], fill="accent1", color="lt1",
                  size=15),
              arrow(210, 179, 268, 208), arrow(210, 269, 268, 240),
              box(560, 100, 200, 66, ["**Label classifier**", "6 diagnoses"], fill="lt2", line="accent1"),
              box(560, 282, 130, 66, ["**Gradient reversal**", "gradient × (−λ)"], fill="accent2", color="lt1",
                  size=13),
              box(732, 282, 188, 66, ["**Domain discriminator**", "dermoscopy or phone?"], fill="lt2", line="accent2"),
              arrow(458, 205, 560, 134), arrow(458, 245, 560, 314), arrow(690, 315, 732, 315),
              text(776, 115, 144, 40, "loss L~y~ (dermoscopy only)", size=13, color="accent6"),
              text(732, 356, 188, 22, "loss L~d~ (both)", size=13, color="accent6", align="center"),
              box(40, 392, 880, 92, [
                  "The features minimise  L~y~ − λ · L~d~ ;  the discriminator minimises  L~d~.",
                  "λ grows during training: λ(p) = λ~max~ · (2 / (1 + e^−10p^) − 1),  p = progress from 0 to 1, "
                  "λ~max~ = 0.3 (also tried: 0.1)."], fill="lt2", size=15, space=8)])

    # 11 ----------------------------------------------------------------------------------- results
    order = [("baseline", "Baseline (dermoscopy only)", "accent6"), ("dann", "DANN", "accent2"),
             ("smartphone_aug", "Smartphone augmentation", "accent5"), ("ft_baseline_k5", "Fine-tune, k = 5", "accent3"),
             ("ft_smartphone_aug_k5", "Augmentation + fine-tune, k = 5", "accent1"),
             ("ft_baseline_k50", "Fine-tune, k = 50", "accent3"),
             ("ft_smartphone_aug_k50", "Augmentation + fine-tune, k = 50", "accent1"),
             ("ft_baseline_kall", "Fine-tune, all labels", "accent3"),
             ("ft_smartphone_aug_kall", "Augmentation + fine-tune, all", "accent1")]
    values = [m.loc[run].ba for run, _, _ in order]
    deck.add("Labelled phone photos help most; DANN makes it worse", 2, 50,
             f"All numbers are balanced accuracy on phone photos of unseen patients, averaged over three seeds. "
             f"Augmentation alone gives {aug.ba:.2f}. With 50 labelled photos per class after augmentation we reach "
             f"{k50.ba:.2f}, and with all labels {full.ba:.2f}, close to the {base.isic_test_ba:.2f} the baseline had "
             f"on dermoscopy. The price: the fine-tuned model gets worse on dermoscopy, {full.isic_test_ba:.2f}.",
             [chart("bar", 24, 90, 640, 410, [label for _, label, _ in order],
                    [("Balanced accuracy on PAD-UFES-20", values, [f"{v:.3f}" for v in values], "accent1")],
                    size=13, top=0.7, reverse=True, colors=[c for _, _, c in order],
                    alt="balanced accuracy of nine methods on smartphone images"),
              *callout(690, 98, f"{full.gap_recovered_pct:.0f}%",
                       "of the gap recovered: augmentation + fine-tuning on all labels", "accent1"),
              *callout(690, 226, f"+{aug.d_ba:.3f}",
                       f"augmentation alone (95% interval {aug.d_ba_lo:.3f} to {aug.d_ba_hi:.3f})", "accent5"),
              *callout(690, 354, f"{base.isic_test_ba:.2f} → {full.isic_test_ba:.2f}",
                       "the price: balanced accuracy on dermoscopy after fine-tuning", "accent2")])

    # 12 ----------------------------------------------------------------------------------- why DANN failed
    dist = table_features()
    nv = CLASSES.index("NV")
    deck.add("DANN mixed the two domains but not the diseases", 2, 30,
             f"The plots show features of dermoscopy images in blue and phone images in orange. With DANN they overlap, "
             f"so it did what it was designed for, but accuracy fell to {dann.ba:.2f}. We think the different class "
             f"mix is the reason, as theory suggests, but we did not test that explanation separately.",
             [picture(a["tsne_base"], 40, 96, w=270, alt="t-SNE of the baseline features"),
              picture(a["tsne_dann"], 320, 96, w=270, alt="t-SNE of the DANN features"),
              text(40, 416, 550, 20, "blue: dermoscopy (ISIC test)   ·   orange: phone (PAD-UFES-20)", size=12,
                   color="accent6", align="center"),
              grid(610, 104, 310, [
                  ["", "Baseline", "DANN"],
                  ["Domain classifier accuracy", f"{dist['baseline'][0]:.2f}", f"{dist['dann'][0]:.2f}"],
                  ["Proxy A-distance", f"{dist['baseline'][1]:.2f}", f"{dist['dann'][1]:.2f}"],
                  ["Phone BA", f"{base.ba:.3f}", f"{dann.ba:.3f}"],
                  [f"Called nevus (true {pad_share['NV']:.0%})", f"{predicted_share('baseline')[nv]:.0%}",
                   f"{predicted_share('dann')[nv]:.0%}"],
              ], [0.52, 0.24, 0.24], size=13, rowh=34),
              box(610, 300, 310, 140, [
                  f"**Likely cause:** nevi are {isic_share['NV']:.0%} of ISIC but {pad_share['NV']:.0%} of PAD. "
                  "Matching the whole distributions pushes phone images towards nevi.",
                  "We did not test this explanation separately."], fill="lt2", size=14, align="left", space=8),
              text(610, 452, 310, 40, f"The training discriminator ends at {discriminator_accuracy('dann', (0, 1, 2)):.2f} "
                                      "accuracy (0.5 = cannot tell).", size=12, color="accent6")])

    # 13 ----------------------------------------------------------------------------------- Grad-CAM
    cam = table_cam()
    deck.add("Grad-CAM: where the models look", 2, 30,
             "Grad-CAM weights the last feature maps by the gradient of the class score. For our network this equals "
             "the class activation map. On phone photos the baseline puts more attention near the edges, especially "
             "when it is wrong. That is a correlation, not a proof. Looking at the right place is also not enough: "
             "DANN looks at the centre and still fails.",
             [picture(a["cam"], 30, 92, w=640, alt="Grad-CAM maps of five models on three phone images"),
              text(690, 98, 230, 40, "**Peripheral attention** (outer ring; 1 = uniform), baseline", size=14),
              grid(690, 146, 230, [
                  ["Images", "Value"],
                  ["Dermoscopy", f"{cam['isic']:.2f}"],
                  ["Phone", f"{cam['pad']:.2f}"],
                  ["Phone, right", f"{cam['right']:.2f}"],
                  ["Phone, wrong", f"{cam['wrong']:.2f}"],
              ], [0.65, 0.35], size=14, rowh=30),
              box(690, 316, 230, 150, ["Blue: evidence for the predicted class.",
                                       "White line: 60% of the maximum.",
                                       "Correlation, not proof."], fill="lt2", size=14, align="left", space=8)])

    # 14 ----------------------------------------------------------------------------------- gate
    deck.section("Application")
    summary, test, energy = f.gate["summary"], f.gate["test"], f.energy
    rejected = {kind: 1 - test[kind]["accepted"] for kind in ("imagenette", "flowers")}
    deck.add("A second network refuses photos without a lesion", 1, 40,
             "The classifier must choose one of six diseases, even for a photo of a hand or a flower. We first tried "
             "thresholds on its own outputs, which let most unrelated pictures through. A small separate network "
             "trained on lesions, hands, faces, healthy skin and objects works far better, including on two kinds of "
             "pictures it never saw: everyday objects of Imagenette and flowers.",
             [box(40, 100, 96, 48, "Photo", fill="lt2", line="accent1"),
              box(168, 92, 214, 64, ["**Lesion gate**", "MobileNetV3-Small, threshold 0.5"], fill="accent1",
                  color="lt1", size=13),
              box(432, 78, 190, 40, "Classifier + heatmap", fill="lt2", line="accent4", size=13),
              box(432, 134, 190, 40, "“No skin lesion found”", fill="lt2", line="accent2", size=13),
              arrow(136, 124, 168, 124), arrow(382, 110, 432, 98), arrow(382, 138, 432, 154),
              text(388, 82, 42, 18, "yes", size=12, color="accent4"),
              text(388, 150, 42, 18, "no", size=12, color="accent2"),
              grid(40, 196, 590, [
                  ["Rejection method", "Lesion photos kept", "Imagenette rejected", "Flowers rejected"],
                  ["Softmax confidence", f"{energy['msp']['tpr_holdout']:.0%}",
                   f"{1 - energy['msp']['ood']['imagenette']['accepted']:.0%}",
                   f"{1 - energy['msp']['ood']['flowers']['accepted']:.0%}"],
                  ["Energy score", f"{energy['energy']['tpr_holdout']:.0%}",
                   f"{1 - energy['energy']['ood']['imagenette']['accepted']:.0%}",
                   f"{1 - energy['energy']['ood']['flowers']['accepted']:.0%}"],
                  ["**Lesion gate**", f"**{summary['lesion_accepted']:.0%}**", f"**{rejected['imagenette']:.1%}**",
                   f"**{rejected['flowers']:.1%}**"],
              ], [0.34, 0.24, 0.22, 0.2], size=14, rowh=32),
              box(40, 346, 590, 64, f"Healthy skin, hands and faces (test): **{summary['healthy_skin_rejected']:.1%}** "
                                    "rejected", fill="lt2", size=17),
              text(40, 424, 590, 60, "Not tested: other skin conditions such as eczema or acne. They will probably pass "
                                     "the gate and receive one of the six labels.", size=13, color="accent6"),
              picture(FIGURES / "app_reject.png", 660, 92, w=260, alt="the app rejects a photo of healthy skin")])

    # 15 ----------------------------------------------------------------------------------- robustness
    stability = f.stability
    clutter = [c for c in stability["conditions"] if c["degradation"] == "clutter"]
    deck.add("Which image problems disturb the app?", 1, 30,
             "We degraded 24 lesion images with noise, blur, low contrast, bad exposure, colour cast, low resolution, "
             "JPEG and background clutter. Left: how often the predicted class stays the same. Right: how often the "
             "gate still accepts the photo. A small lesion in a busy scene is refused, so the app asks for a close-up.",
             [picture(RESULT / "robustness" / "fig_stability.png", 30, 92, w=660,
                      alt="share of unchanged predictions and gate acceptance under degradations"),
              text(710, 100, 210, 380, [
                  f"{len(stability['degradations'])} degradations × 3 levels, {stability['n_lesions']} lesion images",
                  "Class changes most with noise, low contrast, darkness and clutter",
                  f"Medium clutter: the gate keeps only {clutter[1]['lesions_accepted_by_gate']:.0%}",
                  "Uneven light and colour cast matter least",
                  "Small set; its 12 phone images were in the app model’s training data, so it measures stability, not "
                  "accuracy"], size=14, space=10, bullets=True)])

    # 16 ----------------------------------------------------------------------------------- app
    bench = f.bench
    deck.add("The Android app runs the whole pipeline offline", 2, 30,
             "The app is written in Flutter and runs both networks with ONNX Runtime on the phone. At start it checks "
             "that the phone gives the same probabilities as Python on stored test images. These are the files we "
             "will open if you want to see code.",
             [picture(FIGURES / "app_scores.png", 40, 92, h=345, alt="class scores in the app"),
              picture(FIGURES / "app_heatmap.png", 345, 92, h=345, alt="heatmap in the app"),
              grid(670, 96, 250, [
                  ["mobile/lib/src/", "Does"],
                  ["preprocess.dart", "Pillow-like resize"],
                  ["gate.dart", "lesion or not"],
                  ["classifier.dart", "ONNX Runtime"],
                  ["heatmap.dart", "colour overlay"],
                  ["home_page.dart", "screen and flow"],
              ], [0.5, 0.5], size=13, rowh=28),
              text(670, 286, 250, 150, [
                  f"APK {bench['apk_mb']:.0f} MB, no Internet permission",
                  f"Laptop CPU: gate {bench['models']['gate']['median_ms']:.0f} ms, classifier "
                  f"{bench['models']['classifier']['median_ms']:.0f} ms",
                  "Speed on a real phone was not measured"], size=13, space=8, bullets=True),
              text(40, 450, 600, 30, "Screens from an Android emulator.", size=12, color="accent6")])

    # 17 ----------------------------------------------------------------------------------- demo
    deck.section("Demo and conclusion")
    deck.add("Live demonstration", 0, 150,
             f"{names[2]} operates the phone, {names[1]} explains the stages and runs the same photo on the laptop. "
             "Follow ceng471/presentation/DEMO.md. If the phone or the projector fails, show the figure on this slide "
             "and the laptop script.",
             [box(40, 98, 286, 130, ["**1. A skin lesion**", "gate accepts → six scores → heatmap"], fill="lt2",
                  line="accent4", size=15, space=8),
              box(337, 98, 286, 130, ["**2. Healthy skin**", "gate rejects → no class is shown"], fill="lt2",
                  line="accent2", size=15, space=8),
              box(634, 98, 286, 130, ["**3. The stages on the laptop**",
                                      "python scripts/predict_photo.py ceng471/demo/lesion.jpg --out stages.png"],
                  fill="lt2", line="accent1", size=14, space=8),
              picture(FIGURES / "fig_demo_stages.png", 130, 244, w=700,
                      alt="photo, centre square, network input, activation map, heatmap and scores")])

    # 18 ----------------------------------------------------------------------------------- conclusion
    columns = [
        ("What we found", "accent1", [
            f"Dermoscopy → phone costs {gap.gap_abs:.2f} balanced accuracy",
            f"Augmentation helps without phone data ({base.ba:.2f} → {aug.ba:.2f})",
            f"A few labels help more ({k50.ba:.2f} with 50 per class)",
            "DANN failed here",
            "A separate gate rejects unrelated photos"]),
        ("Limitations", "accent2", [
            f"Accuracy is far too low for diagnosis ({full.ba:.2f} at best)",
            "One phone dataset from one region; skin tones not analysed",
            "No test set of new phone photos; app not timed on a real phone",
            "Only six classes; other conditions are not recognised"]),
        ("What we learned", "accent3", [
            "A test score only holds for pictures like the test pictures",
            "Group splits and balanced accuracy change the story",
            "Resizing filters are part of the model",
            "Aligned features are not aligned classes"]),
    ]
    elements = []
    for i, (head, colour, items) in enumerate(columns):
        x = 40 + i * 298
        elements += [box(x, 98, 284, 340, "", fill="lt2", line=colour),
                     text(x + 14, 110, 256, 26, head, size=18, bold=True, color=colour, font="head"),
                     text(x + 14, 148, 256, 280, items, size=15, space=12, bullets=True)]
    elements.append(box(40, 452, 880, 40, f"Code, report and APK: {t['repository']}  (tag {t['version']})   ·   "
                                          "Thank you. Questions?", fill="dk2", color="lt1", size=14))
    deck.add("Results, limits and what we learned", 0, 40,
             f"{names[1]}: the results and limitations. {names[2]}: what we learned and where to find the code. "
             "Then questions.", elements)


def table_features() -> dict:
    import pandas as pd
    dist = pd.read_csv(RESULT / "features" / "feature_distance.csv").set_index("model")
    return {k: (r.domain_classifier_acc, r.proxy_a_distance) for k, r in dist.iterrows()}


def table_cam() -> dict:
    import pandas as pd
    cam = pd.read_csv(RESULT / "gradcam" / "cam_summary.csv").set_index(["domain", "model"])
    split = pd.read_csv(RESULT / "gradcam" / "cam_summary_by_correct.csv").set_index(["domain", "model", "correct"])
    return {"isic": cam.loc[("isic", "baseline")].border_ratio, "pad": cam.loc[("pad", "baseline")].border_ratio,
            "right": split.loc[("pad", "baseline", True)].border_ratio,
            "wrong": split.loc[("pad", "baseline", False)].border_ratio}


def set_properties(path: Path, t: dict) -> None:
    """PowerPoint records the Office user name of the computer as the author; name the project and the group instead."""
    members = [m["name"] for m in t["members"] if not str(m["name"]).startswith("[")]
    values = {"dc:title": "Domain shift in skin lesion classification", "dc:creator": ", ".join(members) or t["course"],
              "cp:lastModifiedBy": ", ".join(members) or t["course"]}
    with zipfile.ZipFile(path) as source:
        parts = [(info, source.read(info.filename)) for info in source.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for info, data in parts:
            if info.filename == "docProps/core.xml":
                text = data.decode("utf-8")
                for tag, value in values.items():
                    text = re.sub(rf"<{tag}\s*/>|<{tag}>.*?</{tag}>", lambda _: f"<{tag}>{escape(value)}</{tag}>", text)
                data = text.encode("utf-8")
            target.writestr(info, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path, help="folder for one PNG per slide")
    args = parser.parse_args(argv)
    f, t = facts(), team()
    deck = Deck(member_names(t))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        build(deck, f, t, assets(tmp))
        spec = tmp / "deck.json"
        spec.write_text(json.dumps(deck.spec(), ensure_ascii=True), encoding="ascii")
        command = ["powershell", "-NoProfile", "-NonInteractive", "-File",
                   str(Path(__file__).with_name("build_slides.ps1")), "-Spec", str(spec), "-Out", str(OUT)]
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            command += ["-Preview", str(args.preview.resolve())]
        subprocess.run(command, check=True, timeout=900)
    set_properties(OUT, t)
    total = sum(deck.seconds.values())
    print(f"planned time {total / 60:.1f} min: " +
          ", ".join(f"{deck.names[k]} {v / 60:.1f}" for k, v in deck.seconds.items()))


if __name__ == "__main__":
    main()
