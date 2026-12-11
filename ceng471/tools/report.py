"""Build the course report, ceng471/report/CENG471_Report.pdf, from the result files.

    python ceng471/tools/report.py

Needs NumPy, pandas, scikit-learn, Pillow, pypdf and Microsoft Edge or Chrome. Names, student numbers and the group are
read from ceng471/team.json. The methodology, data and implementation sections are in report_method.py, the experiments,
discussion and contributions in report_results.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_method  # noqa: E402
import report_results  # noqa: E402
from common import CENG, SEEDS, Doc, build_pdf, facts, table, team, todo  # noqa: E402

TITLE = "Measuring and Reducing Domain Shift in Deep Learning-Based Multi-Class Skin Lesion Classification"
OUT = CENG / "report" / "CENG471_Report.pdf"

# Denser page than the study guide's: smaller type and margins, a title block instead of a cover page, sections that run
# on without a new page, and figures that float: a figure that does not fit at the bottom of a page moves to the top
# of the next one while the text after it fills the gap (as in LaTeX).
COMPACT_CSS = """
@page { margin: 18mm 18mm 18mm 18mm; }
body { font: 11pt/1.4 Cambria, 'Times New Roman', serif; }
h1 { font-size: 15pt; margin: 0 0 5pt; padding-bottom: 2pt; break-before: page; clear: both; }  /* every main section on a new page */
h2 { font-size: 12.5pt; margin: 8pt 0 3pt; }
h3 { font-size: 11.5pt; margin: 6pt 0 2pt; }
p { margin: 0 0 5pt; }
ul, ol { margin: 0 0 5pt; padding-left: 16pt; }
li { margin-bottom: 1.5pt; }
code, pre { font-size: 9pt; }
pre { padding: 3pt 5pt; margin: 2pt 0 5pt; line-height: 1.25; }
figure { float: left; clear: both; width: 100%; margin: 3pt 0 6pt; }
figcaption, caption { font-size: 9.5pt; line-height: 1.3; }
figcaption { margin-top: 3pt; }
table { font-size: 9pt; line-height: 1.25; margin: 3pt 0 7pt; }
.tablewrap { display: inline-block; width: 100%; break-inside: avoid; }  /* no table is split across two pages */
th { padding: 1.6pt 3pt; }
td { padding: 1.4pt 3pt; }
.eq { margin: 2pt 0 4pt; }
.eq math { font-size: 11.5pt; }
.note { padding: 3pt 7pt; margin: 3pt 0 6pt; }
.grid span { font-size: 8.5pt; }
.small { font-size: 9.5pt; }
.cover { page: auto; width: auto; height: auto; padding: 0 0 4pt; display: block; break-after: auto; }
.cover .course { font-size: 11pt; }
.cover .kind { margin-top: 8pt; font-size: 9.5pt; letter-spacing: 1.2pt; }
.cover .title { font-size: 20pt; margin: 4pt 0 4pt; line-height: 1.18; }
.cover .sub { font-size: 12pt; line-height: 1.3; }
.cover table { margin: 8pt 0 6pt; font-size: 11pt; }
.cover td { padding: 1.5pt 14pt 1.5pt 0; }
.cover .foot { margin-top: 6pt; font-size: 10pt; line-height: 1.4; }
.toc { columns: 1; font-size: 12pt; }
.toc div { margin-bottom: 2pt; }
.toc .l1 { margin-top: 7pt; font-weight: normal; }
.toc .l2 { padding-left: 16pt; }
.toc .dots { margin: 0 4pt; }
.refs { columns: 1; }
.refs p { font-size: 10pt; line-height: 1.3; margin-bottom: 3pt; text-indent: -20pt; padding-left: 20pt;
          break-inside: avoid; }
p:has(+ .eq) { break-after: avoid; }
.grid + figcaption { margin-top: 4pt; }
"""


# Width of every figure in the compact report, in per cent of the text width (the study guide uses the widths given where
# the figures are added). Every figure is wide enough to read when printed.
FIGURE_WIDTHS = {
    "fig:pipeline": "90%", "fig:kernel": "100%", "fig:augstages": "100%", "fig:augpreview": "100%", "fig:dann": "90%",
    "fig:appflow": "72%", "fig:classes": "80%", "fig:samples": "100%",
    "fig:gap": "100%", "fig:confbase": "95%", "fig:methods": "100%", "fig:ftcurve": "90%", "fig:recall": "100%",
    "fig:confbest": "95%", "fig:curves": "100%", "fig:camex": "95%", "fig:tsne": "100%", "fig:resampling": "100%",
    "fig:stages": "80%", "fig:degradations": "100%", "fig:stability": "100%",
}


def front(d: Doc, f, t: dict, toc: str) -> str:
    base, aug, k50 = (f.methods.loc[r] for r in ("baseline", "smartphone_aug", "ft_smartphone_aug_k50"))
    full, dann = f.methods.loc["ft_smartphone_aug_kall"], f.methods.loc["dann"]
    train_images = sum(v[0] for v in f.data["isic"]["counts"].values())
    members = "".join(f"<tr><td>{'Members' if i == 0 else ''}</td><td>{todo(m['name'])}</td><td>{todo(m['id'])}</td></tr>"
                      for i, m in enumerate(t["members"]))
    cover = f"""<section class="cover">
<div class="course">{t['course']} · {t['semester']} Semester</div>
<div class="kind">Term project report</div>
<div class="title">{TITLE}</div>
<div class="sub">From dermoscopic images (ISIC 2019) to smartphone photographs (PAD-UFES-20),
with an on-device Android prototype</div>
<table><tr><td>Group</td><td colspan="2">{todo(t['group'])}</td></tr>
<tr><td></td><td><i>Name</i></td><td><i>Student number</i></td></tr>{members}</table>
<div class="foot">Source code: <a href="{t['repository']}">{t['repository']}</a><br>
Submitted version (git tag): <code>{todo(t['version'])}</code><br>{t['date']}</div>
</section>"""
    abstract = f"""<h1 class="flow" style="margin-top:0">Abstract</h1>
<p>Skin-lesion classifiers are usually trained on dermoscopic images, while primary care and teledermatology work with
smartphone photographs. This project measures how much a convolutional neural network loses when it moves from one image
domain to the other, and how much of that loss can be recovered. An EfficientNet-B0 trained on {train_images:,}
dermoscopic images of ISIC 2019 reached a balanced accuracy of {base.isic_test_ba:.3f} on held-out dermoscopic lesions
but only {base.ba:.3f} on the {f.data['pad']['n_images']:,} smartphone images of PAD-UFES-20, over the six classes the
two datasets share. We compared an image-processing augmentation that imitates phone photography, fine-tuning with 5 to
50 labelled smartphone images per class or with all labels of the training folds, and domain-adversarial training
(DANN), always testing on patients the adapted model had not seen, with {len(SEEDS)} training seeds and patient-level
bootstrap confidence intervals. Augmentation alone raised the smartphone balanced accuracy to {aug.ba:.3f};
augmentation followed by fine-tuning on 50 images per class reached {k50.ba:.3f} ({k50.gap_recovered_pct:.0f}% of the
gap) and fine-tuning on all labelled pool images {full.ba:.3f}. DANN lowered it to {dann.ba:.3f}, although it made the
features of the two domains much harder to tell apart. The best recipe was exported to ONNX and runs entirely on an
Android phone, behind a second small network that rejects photos without a skin lesion, with the training preprocessing
reimplemented on the device and a heatmap of the evidence for each prediction. The system is a research prototype, not a
medical device.</p>
"""
    return (f'{cover}{abstract}<div style="break-after: page"></div>'
            f'<h1 class="flow" style="margin-top:0">Contents</h1>{toc}<div style="break-after: page"></div>')


def introduction(d: Doc, f):
    d.heading(1, "Introduction", label="sec:intro")
    d.heading(2, "Motivation")
    d.p(f"Early detection matters in skin cancer, and convolutional neural networks (CNNs) have reached "
        f"dermatologist-level results on large collections of skin images {d.cite('esteva')}. Much of this work uses "
        "dermoscopic images, taken with a dermatoscope that magnifies the skin and lights it evenly. In primary "
        "care and teledermatology, however, the available picture is often an ordinary smartphone photograph. It "
        "differs from a dermoscopic image in scale, framing, illumination, colour balance, focus and background, and "
        "the photographed patients differ too. A classifier that looks accurate on dermoscopic test data may therefore "
        "fail exactly where an application would use it. This difference between the data a model learns from and the "
        "data it meets is called domain shift; here the source domain is dermoscopy and the target "
        "domain is smartphone photography.")
    d.p("The project has two parts: a controlled study that measures the shift and tries to reduce it, and an Android "
        "application that runs the best model on a phone, so that its behaviour can be tried on real photographs.")

    d.heading(2, "Problem statement")
    d.table("tab:problem", "Specification of the problem.", ["Aspect", "Specification"], [
        ["Input", "One colour photograph of a skin spot (JPEG or PNG, any size). In the study: ISIC 2019 dermoscopic "
                  "images and PAD-UFES-20 smartphone images."],
        ["Output", "Whether the photo shows a skin lesion; if it does, a probability for each of six classes (actinic "
                   "keratosis AK, basal cell carcinoma BCC, melanoma MEL, melanocytic nevus NV, squamous cell carcinoma "
                   "SCC, benign keratosis BKL) and a heatmap of the regions supporting the top class. In the study: "
                   "classification metrics with 95% confidence intervals."],
        ["Processing stages", "Decoding and EXIF orientation → centre square → anti-aliased bicubic resize to 256×256 → "
                              "bilinear resize to 224×224 and normalisation → lesion gate → CNN classifier → softmax "
                              "and class activation map → heatmap overlay."],
        ["Application context", "Research on using dermoscopy-trained classifiers in primary care or teledermatology; an "
                                "Android prototype for testing the model. Not a medical device."],
        ["Technical constraints", "Training on a Google Colab GPU; inference fully on the phone without a network "
                                  "connection (Android 7.0, API 24, or newer); the phone must preprocess like the "
                                  "training code; no patient may appear in both training and test data."],
        ["Success criteria", "(1) The domain gap is measured with a confidence interval. (2) At least one method "
                             "improves smartphone balanced accuracy with a paired 95% interval above zero. (3) No "
                             "group appears in two data partitions. (4) The phone reproduces the model outputs computed "
                             "in Python (probability differences below 0.002). (5) The lesion gate accepts at least 99% "
                             "of validation lesion photos and rejects unrelated pictures."],
    ], num_from=99, widths=["19%", "81%"], keep=False)

    d.heading(2, "Research questions")
    d.table("tab:rq", "Research questions and the measurements that answer them.",
            ["Question", "Measurement", "Where"], [
                ["RQ1. How much performance is lost from dermoscopy to smartphone images?",
                 "Same baseline model on the ISIC test split and on all PAD-UFES-20 images: balanced accuracy, "
                 "macro-F1, per-class recall, cluster bootstrap intervals.", d.ref("sec:gap")],
                ["RQ2. How much can augmentation that imitates phone photos recover without target data?",
                 "Augmentation model against baseline on PAD-UFES-20, paired intervals.", d.ref("sec:methods-results")],
                ["RQ3. How much do a few labelled smartphone images help, and does augmentation still help then?",
                 "Fine-tuning with k = 5, 10, 20, 50 per class or all, from both starting models, tested on unseen "
                 "patients.", d.ref("sec:finetune-results")],
                ["RQ4. Does unsupervised adversarial adaptation (DANN) help?",
                 "DANN with unlabeled target folds against the baseline; domain distance of the features.",
                 d.ref("sec:dann-results")],
                ["RQ5. Where do the models look in each domain?",
                 "Grad-CAM statistics and examples.", d.ref("sec:gradcam-results")],
                ["RQ6. Can the app avoid classifying photos without a lesion, and how do common image degradations "
                 "affect it?", "Acceptance and rejection rates of the lesion gate; stability under 11 degradations at "
                               "three levels.", d.ref("sec:gate-results")],
            ], num_from=99, widths=["38%", "49%", "13%"])

    d.heading(2, "Scope, assumptions and limits")
    d.ul(["Only the six diagnoses shared by the two datasets are considered. Other skin conditions are out of scope and "
          "would be given one of the six labels if they pass the lesion gate.",
          "The photo is a close-up with the lesion near the centre; only the centre square is analysed.",
          "Only the image is used: no age, anatomical site or patient history.",
          "No lesion segmentation: neither dataset provides lesion masks.",
          "No clinical accuracy target is claimed. The goal is to measure and reduce the domain gap; the accuracy reached "
          "is far below what a diagnostic tool would need."])

    d.heading(2, "Own work and external components")
    d.table("tab:own", "What was implemented in this project and what is used from outside.",
            ["Area", "Implemented in this project", "External"], [
                ["Data", "Dataset loaders, label harmonisation, grouped splits, image cache.",
                 "ISIC 2019, PAD-UFES-20 and the gate pictures; pandas, scikit-learn (StratifiedGroupKFold), Pillow."],
                ["Image processing", "GPU augmentation chain, degradation study, Dart port of Pillow's resampling.",
                 "Pillow's resampling algorithm (ported with attribution), PyTorch tensor operations."],
                ["Models and training", "Classifier head, gradient-reversal layer, domain discriminator, training loops, "
                 "fine-tuning, lesion gate.", "torchvision EfficientNet-B0 and MobileNetV3-Small with ImageNet weights; "
                 "PyTorch."],
                ["Evaluation", "Metrics, cluster bootstrap, Grad-CAM and its statistics, feature-distance analysis.",
                 "scikit-learn (AUROC, logistic regression, t-SNE), Matplotlib."],
                ["Application", "ONNX export with checks, Flutter app, heatmap, self-check.",
                 "ONNX Runtime, Flutter and the packages listed in " + d.ref("sec:impl-env") + "."],
            ], num_from=99, widths=["17%", "44%", "39%"])
    d.heading(2, "Organisation of the report")
    d.p(f"{d.ref('sec:related')} reviews related work. {d.ref('sec:method')} explains the image-processing and learning "
        f"methods, {d.ref('sec:data')} the datasets and splits, and {d.ref('sec:impl')} the software. "
        f"{d.ref('sec:experiments')} presents the experiments and {d.ref('sec:discussion')} discusses them. "
        f"{d.ref('sec:contrib')} states the individual contributions, and {d.ref('sec:conclusion')} concludes.")


def related_work(d: Doc, f):
    d.heading(1, "Related work", label="sec:related")
    d.heading(2, "Central studies")
    d.p(f"{d.ref('tab:studies')} compares the studies that shaped the design: image-based skin-cancer classification, "
        "domain adaptation and robustness, rejection of unfamiliar inputs and consumer applications.")
    d.table("tab:studies", "Analytical comparison of central studies.",
            ["Study", "Objective, method and data", "Main findings", "Limitations for our question", "Relevance here"], [
        [f"Esteva et al., 2017 {d.cite('esteva')}",
         "One CNN for skin lesions from images; ImageNet pretraining; 129,450 clinical images of 2,032 diseases.",
         "Performance on par with 21 dermatologists on biopsy-proven tasks.",
         "Does not isolate the change from one image type to another.",
         "Transfer learning from ImageNet works for skin images."],
        [f"Gessert et al., 2020 {d.cite('gessert')}",
         "Winning solution of the ISIC 2019 challenge: ensemble of multi-resolution EfficientNets with loss balancing, "
         "external data and metadata.",
         "Balanced accuracy 74.2% in cross-validation, 63.6% on the official test set (first place).",
         "Large ensemble, impractical on a phone; dermoscopy only.",
         "Supports EfficientNet and class balancing; internal validation was far more optimistic than the test."],
        [f"Daneshjou et al., 2022 {d.cite('daneshjou')}",
         "Test of dermatology AI on a curated, diverse set of 656 clinical images.",
         "ROC-AUC 27–36% below the original results, worse for dark skin; fine-tuning on the new data closed the gap.",
         "Small test set.",
         "External images can expose a large gap that fine-tuning reduces, as in our results."],
        [f"Ganin et al., 2016 {d.cite('dann')}",
         "Features that predict the class but not the domain, learned through a gradient-reversal layer; standard "
         "adaptation benchmarks.",
         "Better target accuracy on the benchmarks without target labels.",
         "Aligns overall feature distributions, not classes.",
         "Our unsupervised method."],
        [f"Zhao et al., 2019 {d.cite('invariant_limits')}",
         "Theory of domain-invariant representations.",
         "With different label distributions, invariance plus low source error does not guarantee low target error.",
         "Theoretical bounds.",
         "A likely reason for the failure of DANN here."],
        [f"Hendrycks and Dietterich, 2019 {d.cite('hendrycks')}",
         "Benchmarks of common image corruptions and perturbations at graded severities.",
         "Standard classifiers lose accuracy under corruptions.",
         "Natural images, not skin.",
         "Model for our degradation study."],
        [f"Liu et al., 2020 {d.cite('energy')}",
         "Out-of-distribution detection with the energy of the classifier logits.",
         "Better separation than the softmax confidence.",
         "Needs a threshold; depends on the classifier.",
         "Our first rejection method; weak here."],
        [f"Freeman et al., 2020 {d.cite('freeman')}",
         "Systematic review of algorithm-based smartphone apps for skin-cancer risk (9 studies, 6 apps).",
         "SkinScan: 0% sensitivity on 15 images; SkinVision: sensitivity 80% (63–92), specificity 78% (67–87). Apps "
         "cannot be relied on to detect all skin cancers.",
         "Few and small studies.",
         "Why our application is labelled a research prototype."],
    ], num_from=99, widths=["14%", "25%", "27%", "14%", "20%"], keep=False)

    minutes = f.training["median"]
    ft_minutes = [v for k, v in minutes.items() if k.startswith("ft_")]
    d.heading(2, "Alternative approaches")
    d.table("tab:alternatives", "Ways to handle the shift, with the median training time of one run measured here "
                                "(Colab GPU).",
            ["Approach", "Assumption", "Cost", "Strengths", "Weaknesses"], [
        ["Train on dermoscopy only", "Source and target look alike.", f"{minutes['baseline']:.1f} min",
         "Simple; no target data.", "Large gap (the baseline)."],
        ["Augmentation imitating the target", "Differences can be written as image operations.",
         f"{minutes['smartphone_aug']:.1f} min", "No target data; keeps source accuracy.", "Modest gain."],
        ["Fine-tuning on target labels", "Some labelled target images exist.",
         f"{min(ft_minutes):.1f}–{max(ft_minutes):.1f} min on top of a source model",
         "Largest gain.", "Needs expert labels; loses source accuracy."],
        [f"Adversarial alignment (DANN) {d.cite('dann')}", "Unlabeled target images; similar class mix.",
         f"{minutes['dann']:.1f} min", "No target labels.", "Failed here."],
        [f"Class-conditional or label-shift-aware alignment {d.cite('label_shift')}",
         "Class predictions or label ratios can be estimated.", "not measured",
         "Designed for different class mixes.", "More complex; not implemented."],
        [f"Segmentation + hand-crafted features + classifier {d.cite('gonzalez')}",
         "The lesion can be segmented reliably.", "not measured", "Interpretable features.",
         "Segmentation is hard on cluttered phone photos; no masks to check it."],
    ], num_from=99, widths=["23%", "23%", "15%", "17%", "22%"], keep=False)

    d.heading(2, "Existing applications")
    d.p(f"Consumer applications that rate a mole from a phone photo exist. The systematic review of Freeman et al. "
        f"{d.cite('freeman')} found few and small studies, large differences between applications and missed skin "
        "cancers. Our prototype therefore does not give advice: it shows model outputs together with its measured error "
        "rate and a warning, and refuses to classify pictures in which it finds no lesion.")

    d.heading(2, "Software repositories consulted")
    d.table("tab:repos", "Repositories consulted or used, with licence and role in this project.",
            ["Repository", "Authors", "Licence", "Relevant files", "Use here"], [
        ["github.com/pytorch/vision", "PyTorch team", "BSD-3", "models/efficientnet.py, mobilenetv3.py",
         "Library: architectures and ImageNet weights (not modified)."],
        ["github.com/python-pillow/Pillow", "J. A. Clark and contributors", "MIT-CMU", "src/libImaging/Resample.c",
         "Resampling ported to Dart (mobile/lib/src/preprocess.dart) with attribution."],
        ["github.com/ngessert/isic2019", "N. Gessert", "MIT", "train.py, eval.py, models.py, ensemble.py",
         "Consulted; no code included."],
        ["github.com/jacobgil/pytorch-grad-cam", "J. Gildenblat", "MIT", "grad_cam.py, base_cam.py",
         "Consulted; no code included."],
        ["github.com/fungtion/DANN", "fungtion", "MIT", "models/functions.py, model.py",
         "Consulted; no code included."],
        ["github.com/thuml/Transfer-Learning-Library", "Jiang, Chen, Fu, Long", "MIT",
         "tllib/alignment/dann.py, cdan.py", "Consulted; no code included."],
        ["github.com/microsoft/onnxruntime", "Microsoft", "MIT", "runtime library", "Runs the models (not modified)."],
        ["github.com/masicai/flutter_onnxruntime", "masicai", "MIT", "Flutter plugin", "Dependency, version 1.9.0."],
        ["github.com/brendan-duncan/image", "B. Duncan", "MIT", "image decoders, EXIF", "Dependency, version 4.13.1."],
    ], num_from=99, widths=["27%", "14%", "9%", "22%", "28%"], keep=False)
    d.p("The datasets and their licences are listed in " + d.ref("sec:data") + "; the notices for the ported code and "
        "the dependencies are in <code>THIRD_PARTY_NOTICES.md</code>.")


def conclusion(d: Doc, f):
    base, aug, k50 = (f.methods.loc[r] for r in ("baseline", "smartphone_aug", "ft_smartphone_aug_k50"))
    full, dann = f.methods.loc["ft_smartphone_aug_kall"], f.methods.loc["dann"]
    gap = f.gap.loc["Balanced accuracy"]
    summary = f.gate["summary"]
    d.heading(1, "Conclusion and future work", label="sec:conclusion")
    d.p("The research questions are answered as follows.")
    d.ul([f"RQ1. A dermoscopy-trained CNN lost {gap.gap_abs:.3f} balanced accuracy on smartphone images "
          f"({base.isic_test_ba:.3f} → {base.ba:.3f}, 95% interval of the gap {gap.gap_lo:.3f}–{gap.gap_hi:.3f}).",
          f"RQ2. Augmentation imitating phone photos, without any target data, raised it to {aug.ba:.3f} "
          f"(+{aug.d_ba:.3f} [{aug.d_ba_lo:.3f}, {aug.d_ba_hi:.3f}]) and kept the dermoscopy accuracy.",
          f"RQ3. Labelled smartphone images helped most: with 50 per class after augmentation {k50.ba:.3f}, with "
          f"all labelled pool images {full.ba:.3f}. Starting from the augmentation model was better at every subset size.",
          f"RQ4. DANN made the two domains look similar in feature space but lowered accuracy to {dann.ba:.3f}.",
          "RQ5. On smartphone images the baseline looked away from the centre more often, especially when it was "
          "wrong.",
          f"RQ6. A separate lesion gate accepted {summary['lesion_accepted']:.1%} of test lesion photos and "
          f"rejected {summary['healthy_skin_rejected']:.1%} of healthy-skin pictures and "
          f"{summary['unseen_rejected']:.1%} of kinds of pictures it had never seen; clutter, noise and strong "
          "under-exposure were the degradations that disturbed the system most."])
    d.p("Future work, in order of expected value:")
    d.ul(["Evaluate on an independent set of phone photographs (lesions and healthy skin), ideally with skin-tone "
          "information, and time the application on physical phones.",
          "Combine fine-tuning with source images, or use linear probing before fine-tuning, to keep dermoscopy accuracy.",
          "Try class-conditional or prior-aware adaptation, and choose λ on a target validation split.",
          "Segment the lesion first (classical thresholding or a learned mask) and crop around it, to remove background.",
          "Add a few clinical variables, as in smartphone-based work, and calibrate the probabilities."])


def appendices(d: Doc, f):
    d.start_appendices()
    d.heading(1, "Results of every seed", label="app:seeds")
    per_seed = table("table_per_seed.csv")
    names = f.methods["method"].to_dict()
    rows = []
    for run, group in per_seed.groupby("run", sort=False):
        values = {int(s): g for s, g in zip(group.seed, group.ba)}
        rows.append([names.get(run, run)] + [f"{values[s]:.3f}" if s in values else "–" for s in SEEDS])
    d.table("tab:seeds", "Balanced accuracy on PAD-UFES-20 for each training seed.",
            ["Method"] + [f"seed {s}" for s in SEEDS], rows, widths=["46%", "18%", "18%", "18%"], keep=False)

    pairs = table("table_pairwise.csv")
    pairs = pairs[pairs.run_a.isin(names) & pairs.run_b.isin(names)]
    d.heading(1, "Paired differences between methods", label="app:pairs")
    d.table("tab:pairs", "Differences in balanced accuracy on identical bootstrap resamples (first minus second).",
            ["First", "Second", "Difference", "95% interval"],
            [[names[r.run_a], names[r.run_b], f"{r.d_ba:+.3f}", f"[{r.d_ba_lo:+.3f}, {r.d_ba_hi:+.3f}]"]
             for r in pairs.itertuples()], num_from=2, widths=["31%", "31%", "16%", "22%"], keep=False)


def main():
    f, t, d = facts(), team(), Doc()
    d.fig_widths = FIGURE_WIDTHS
    d.toc_depth = 1  # main sections only, so that the contents fit on one page
    introduction(d, f)
    related_work(d, f)
    report_method.methodology(d, f)
    report_method.datasets(d, f)
    report_method.implementation(d, f)
    report_results.experiments(d, f)
    report_results.discussion(d, f)
    report_results.contributions(d, f, t)
    conclusion(d, f)
    d.heading(1, "References", numbered=False)
    d.references()
    appendices(d, f)
    unused = set(FIGURE_WIDTHS) - set(d.labels)
    if unused:
        raise SystemExit(f"FIGURE_WIDTHS names figures that do not exist: {sorted(unused)}")
    pages = build_pdf(d, lambda toc: front(d, f, t, toc), OUT, TITLE, extra_css=COMPACT_CSS)
    print(f"{OUT} written: {pages} pages, {d.n['Figure']} figures, {d.n['Table']} tables, {len(d.cited)} references")


if __name__ == "__main__":
    main()
