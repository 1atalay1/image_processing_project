"""Experiments, discussion and individual contributions of the course report (used by report.py).

Every number comes from the files under result/; nothing is typed in by hand.
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from common import (FIGURES, RESULT, ROOT, SEEDS, Doc, example_rows, pad_predictions, per_class_metrics, read_json,
                    table, todo)
from contributions import CATEGORIES, LEARNING, PERSON_1, PERSON_2
from domainshift.labels import CLASSES

ADAPTED_FT = [(k, f"ft_baseline_k{k}", f"ft_smartphone_aug_k{k}") for k in (5, 10, 20, 50, "all")]


def predicted_share(run: str, seeds=SEEDS) -> np.ndarray:
    """Share of the PAD-UFES-20 images that a method assigns to each class, averaged over the seeds."""
    shares = []
    for s in seeds:
        probs = pad_predictions(run, s)[1]
        shares.append(np.bincount(probs.argmax(1), minlength=len(CLASSES)) / len(probs))
    return np.mean(shares, axis=0)


def discriminator_accuracy(run: str, seeds) -> float:
    """Accuracy of the domain discriminator in the last training epoch, averaged over seeds and folds."""
    return float(np.mean([pd.read_csv(RESULT / f"seed{s}" / f"{run}_fold{k}" / "history.csv").dom_acc.iloc[-1]
                          for s in seeds for k in range(5)]))


def _interval(v, lo, hi) -> str:
    return f"{v:.3f} <span class='small'>[{lo:.3f}, {hi:.3f}]</span>"


# ------------------------------------------------------------------------------------------- experiments
def experiments(d: Doc, f):
    m = f.methods
    base, aug, dann = m.loc["baseline"], m.loc["smartphone_aug"], m.loc["dann"]
    full, k50 = m.loc["ft_smartphone_aug_kall"], m.loc["ft_smartphone_aug_k50"]
    counts = f.data["isic"]["counts"]
    n_train, n_test = (sum(v[i] for v in counts.values()) for i in (0, 2))
    n_pad = f.data["pad"]["n_images"]
    tr = f.training

    d.heading(1, "Experiments and results", label="sec:experiments")
    d.heading(2, "Experimental setup")
    d.p(f"All trainings of the study ran on a Google Colab GPU: {tr['runs']} runs, {tr['total_hours']:.1f} GPU-hours in "
        f"total. Analyses and measurements that need no training ran on the laptop described in {d.ref('tab:env')}. Each "
        "method is trained with three seeds (0, 1, 2), which change the initial weights of the new layers, the order of "
        "the images, the augmentation draws and the labelled subsets. Reported values are means over the seeds.")
    d.table("tab:experiments", "Experiments. PAD-UFES-20 folds never share a patient.",
            ["Experiment", "Training data", "Test data", "Runs"], [
        ["Baseline", f"ISIC training split ({n_train:,} images), standard augmentation",
         f"ISIC test split ({n_test:,}); all of PAD-UFES-20 ({n_pad:,})", "3"],
        ["Smartphone augmentation", "ISIC training split, smartphone-style augmentation", "as the baseline", "3"],
        ["Fine-tuning from the baseline or the augmentation model",
         "k = 5, 10, 20, 50 per class, or all, from 4 PAD folds", "the 5th PAD fold; ISIC test split",
         "2 × 5 × 5 × 3 = 150"],
        ["DANN, λ<sub>max</sub> = 0.3", "ISIC training split + unlabeled images of 4 PAD folds",
         "the 5th PAD fold; ISIC test split", "15"],
        ["DANN, λ<sub>max</sub> = 0.1 (sensitivity)", "as above, seed 0", "as above", "5"],
    ], num_from=3, widths=["27%", "34%", "27%", "12%"])

    # ---- RQ1 -----------------------------------------------------------------------------------
    d.heading(2, "Domain gap of the baseline (RQ1)", label="sec:gap")
    rows = [[name, _interval(r.in_domain, r.in_lo, r.in_hi), _interval(r.cross_domain, r.cross_lo, r.cross_hi),
             _interval(r.gap_abs, r.gap_lo, r.gap_hi), f"{r.gap_rel_pct:.0f}%"] for name, r in f.gap.iterrows()]
    d.table("tab:gap", "Baseline on dermoscopic (in-domain) and smartphone (cross-domain) images; 95% cluster bootstrap "
                       "intervals.", ["Metric", "ISIC test", "PAD-UFES-20", "Gap", "Relative"], rows,
            widths=["22%", "23%", "23%", "22%", "10%"])
    majority = max(sum(v) for v in f.data["pad"]["counts"].values()) / n_pad
    shares = predicted_share("baseline")
    mel_true = sum(f.data["pad"]["counts"]["MEL"]) / n_pad
    ak_recall = table("table_per_class_recall.csv").set_index("run").loc["baseline", "AK"]
    ba = f.gap.loc["Balanced accuracy"]
    d.p(f"The same model that reaches a balanced accuracy of {ba.in_domain:.3f} on unseen dermoscopic lesions reaches "
        f"{ba.cross_domain:.3f} on smartphone images, a loss of {ba.gap_abs:.3f} ({ba.gap_rel_pct:.0f}%). The overall "
        f"accuracy ({base.acc:.3f}) is even below that of always answering the most frequent smartphone class "
        f"({majority:.3f}). The errors are systematic: the model labels {shares[CLASSES.index('MEL')]:.0%} of the "
        f"smartphone images as melanoma although only {mel_true:.0%} are melanomas, and it recognises only "
        f"{ak_recall:.0%} of the actinic keratoses ({d.ref('fig:gap')}, {d.ref('fig:confbase')}).")
    d.figure("fig:gap", "Baseline: overall metrics and per-class recall in both domains with 95% intervals.",
             RESULT / "report" / "fig_domain_gap_baseline.png")
    d.figure("fig:confbase", "Row-normalised confusion matrices of the baseline (rows: true class).",
             RESULT / "report" / "fig_confusion_baseline.png", width="92%")

    # ---- methods -------------------------------------------------------------------------------
    d.heading(2, "Comparison of the methods (RQ2)", label="sec:methods-results")
    rows = []
    for run, r in m.iterrows():
        delta = "–" if run == "baseline" else _interval(r.d_ba, r.d_ba_lo, r.d_ba_hi)
        rows.append([r.method, _interval(r.ba, r.ba_lo, r.ba_hi), f"{r.f1:.3f}", f"{r.isic_test_ba:.3f}", delta,
                     "–" if run == "baseline" else f"{r.gap_recovered_pct:.0f}%"])
    d.table("tab:methods", "All methods on PAD-UFES-20 (balanced accuracy with 95% interval and macro-F1), their balanced "
                           "accuracy on the ISIC test split, the paired difference to the baseline and the share of the "
                           "gap recovered. DANN with λ = 0.1 has one seed.",
            ["Method", "PAD BA", "PAD F1", "ISIC BA", "Δ PAD BA", "Gap"], rows,
            widths=["26%", "23%", "9%", "9%", "23%", "10%"], keep=False)
    better = sum(1 for run, r in m.iterrows() if run not in ("baseline", "dann_l0.1") and r.d_ba_lo > 0)
    per_seed = table("table_per_seed.csv").set_index(["run", "seed"]).ba
    seed_gain = [per_seed.loc[("smartphone_aug", s)] - per_seed.loc[("baseline", s)] for s in SEEDS]
    recall = table("table_per_class_recall.csv").set_index("run")
    change = recall.loc["smartphone_aug", CLASSES] - recall.loc["baseline", CLASSES]
    d.p(f"{better} of the 12 adapted methods are better than the baseline with a paired 95% interval above zero; DANN "
        f"is worse ({d.ref('fig:methods')}). Smartphone-style augmentation, which uses no smartphone data at all, adds "
        f"{aug.d_ba:.3f} balanced accuracy and keeps the dermoscopy accuracy ({aug.isic_test_ba:.3f} against "
        f"{base.isic_test_ba:.3f}). Its effect varies between seeds ({min(seed_gain):+.3f} to {max(seed_gain):+.3f}) and "
        f"between classes: recall of benign keratosis rises by {change['BKL']:+.2f}, of melanoma it changes by "
        f"{change['MEL']:+.2f}.")
    d.figure("fig:methods", "Balanced accuracy and macro-F1 on PAD-UFES-20; the line marks the baseline on dermoscopy.",
             RESULT / "report" / "fig_methods.png", width="96%")

    # ---- fine-tuning ---------------------------------------------------------------------------
    d.heading(2, "Fine-tuning on a few labelled smartphone images (RQ3)", label="sec:finetune-results")
    gains = [m.loc[a].ba - m.loc[b].ba for _, b, a in ADAPTED_FT]
    ft_isic = [m.loc[r].isic_test_ba for _, b, a in ADAPTED_FT for r in (a, b)]
    mel_pool = sum(f.data["pad"]["counts"]["MEL"]) * 4 // 5
    d.p(f"Performance grows steadily with the number of labelled smartphone images ({d.ref('fig:ftcurve')}). Starting "
        f"from the augmentation model is better at every size, by {min(gains):.3f} to {max(gains):.3f}, so augmentation "
        f"and labels complement each other: with 50 images per class they recover {k50.gap_recovered_pct:.0f}% of the "
        f"gap, with every labelled image of the four folds {full.gap_recovered_pct:.0f}%. Melanoma is rare: four folds "
        f"hold only about {mel_pool} melanomas, so k = 50 uses all of them. The price is paid on the source domain: "
        f"fine-tuned models reach only {min(ft_isic):.2f}–{max(ft_isic):.2f} balanced accuracy on dermoscopy (baseline "
        f"{base.isic_test_ba:.2f}), because training continues on smartphone images alone.")
    d.figure("fig:ftcurve", "Smartphone balanced accuracy against the number of labelled images per class (bands: 95% "
                            "intervals).", RESULT / "report" / "fig_finetune_curve.png", width="92%")
    d.figure("fig:recall", "Per-class recall of every method on PAD-UFES-20 and its change from the baseline.",
             RESULT / "report" / "fig_per_class_recall.png")
    d.figure("fig:confbest", "Row-normalised confusion matrices on PAD-UFES-20: baseline and augmentation plus "
                             "fine-tuning with 50 images per class.",
             RESULT / "report" / "fig_confusion_best_method.png", width="92%")

    # ---- per-class precision/recall/F1 ---------------------------------------------------------
    d.heading(2, "Precision, recall, F1 and AUROC per class")
    stats = {name: per_class_metrics(name) for name in ("baseline", "ft_smartphone_aug_kall")}
    rows = []
    for i, c in enumerate(CLASSES):
        row = [c]
        for name in stats:
            row += [f"{stats[name][k][i]:.2f}" for k in ("precision", "recall", "f1", "auroc")]
        rows.append(row)
    rows.append(["Mean"] + [f"{np.mean(stats[n][k]):.2f}" for n in stats for k in ("precision", "recall", "f1", "auroc")])
    d.table("tab:perclass", "Per-class results on PAD-UFES-20: baseline (left) and augmentation plus fine-tuning on all "
                            "labelled pool images (right), the recipe used in the application.",
            ["Class", "P", "R", "F1", "AUROC", "P", "R", "F1", "AUROC"], rows)
    share_full = predicted_share("ft_smartphone_aug_kall")
    scc = pad_confusion_row("ft_smartphone_aug_kall", "SCC")
    best = stats["ft_smartphone_aug_kall"]
    assert np.all(best["auroc"] > stats["baseline"]["auroc"]), "the text below says that every AUROC rises"
    d.p(f"Adaptation improves the ranking as well as the decisions: the AUROC of every class rises. The weakest class is "
        f"squamous cell carcinoma (recall {best['recall'][CLASSES.index('SCC')]:.2f}): "
        f"{scc['BCC']:.0%} of SCC images are called basal cell carcinoma and {scc['AK']:.0%} actinic keratosis, its "
        "closest relatives (AK can develop into SCC, and SCC and BCC are both carcinomas). Melanoma has a high AUROC but "
        f"a precision of only {best['precision'][CLASSES.index('MEL')]:.2f}: with a prevalence of {mel_true:.0%}, even a "
        "small false-alarm rate on all other images produces as many false melanomas as true ones. The predicted class "
        f"mix now follows the data (nevi: {share_full[CLASSES.index('NV')]:.0%} predicted, "
        f"{sum(f.data['pad']['counts']['NV']) / n_pad:.0%} true).")

    # ---- DANN ----------------------------------------------------------------------------------
    d.heading(2, "Domain-adversarial training (RQ4)", label="sec:dann-results")
    low = m.loc["dann_l0.1"]
    nv = CLASSES.index("NV")
    nv_true = sum(f.data["pad"]["counts"]["NV"]) / n_pad
    nv_isic = sum(counts["NV"]) / sum(sum(v) for v in counts.values())
    d.table("tab:dann", "Effect of the adversarial weight λ<sub>max</sub>. The discriminator accuracy is for the last "
                        "epoch; 0.5 would mean that it cannot tell the domains apart.",
            ["Model", "PAD BA", "ISIC BA", "Images called NV (true: " + f"{nv_true:.0%})", "Discriminator accuracy"], [
        ["Baseline", f"{base.ba:.3f}", f"{base.isic_test_ba:.3f}", f"{predicted_share('baseline')[nv]:.0%}", "–"],
        ["DANN, λ = 0.3 (3 seeds)", f"{dann.ba:.3f}", f"{dann.isic_test_ba:.3f}", f"{predicted_share('dann')[nv]:.0%}",
         f"{discriminator_accuracy('dann', SEEDS):.2f}"],
        ["DANN, λ = 0.1 (seed 0)", f"{low.ba:.3f}", f"{low.isic_test_ba:.3f}",
         f"{predicted_share('dann_l0.1', (0,))[nv]:.0%}", f"{discriminator_accuracy('dann_l0.1', (0,)):.2f}"],
    ], widths=["30%", "13%", "13%", "24%", "20%"])
    epochs = np.mean([pd.read_csv(RESULT / f"seed{s}" / f"dann_fold{k}" / "history.csv").pad_test_fold_ba.values
                      for s in SEEDS for k in range(5)], axis=0)
    best_epoch = int(np.argmax(epochs))
    d.p(f"DANN lowers balanced accuracy from {base.ba:.3f} to {dann.ba:.3f} ({dann.d_ba:+.3f} "
        f"[{dann.d_ba_lo:+.3f}, {dann.d_ba_hi:+.3f}]) although dermoscopy accuracy is kept. The training curves "
        f"({d.ref('fig:curves')}) show the discriminator becoming confused while smartphone accuracy falls: averaged over "
        f"all folds and seeds it was {epochs[best_epoch]:.2f} after epoch {best_epoch + 1}, when λ was still small, and "
        f"{epochs[-1]:.2f} after the last. The likely cause is the different class mix: nevi are {nv_isic:.0%} of ISIC "
        f"but {nv_true:.0%} of "
        "PAD-UFES-20. Making the two feature distributions equal then pushes smartphone images of all classes towards "
        f"the source distribution, dominated by nevi, which is why {predicted_share('dann')[nv]:.0%} of the smartphone "
        f"images are called nevus. Theory predicts this risk {d.cite('invariant_limits', 'label_shift')}; we did not test "
        "this explanation separately, for example by re-weighting the source classes. A weaker λ reduces the damage "
        f"but does not help ({low.d_ba:+.3f} [{low.d_ba_lo:+.3f}, {low.d_ba_hi:+.3f}], one seed). No target labels "
        "were used to tune λ or to stop training early, as that would break the unsupervised setting.")
    d.figure("fig:curves", "Left: validation curves of the source-only models (the smartphone curve is only watched). "
                           "Right: DANN on fold 0 with the accuracy of the domain discriminator.",
             RESULT / "report" / "fig_training_curves.png")

    # ---- Grad-CAM ------------------------------------------------------------------------------
    d.heading(2, "Where the models look: Grad-CAM (RQ5)", label="sec:gradcam-results")
    cam = pd.read_csv(RESULT / "gradcam" / "cam_summary.csv")
    names = {"baseline": "Baseline", "smartphone_aug": "Smartphone aug.", "ft_baseline_k20": "Fine-tune (k=20)",
             "ft_smartphone_aug_k50": "Aug + fine-tune (k=50)", "dann": "DANN"}
    rows = [[names[r.model], "ISIC" if r.domain == "isic" else "PAD", f"{r.center_ratio:.2f}", f"{r.border_ratio:.2f}",
             f"{r.entropy:.2f}", f"{r.iou_vs_base:.2f}", f"{r.accuracy:.2f}"] for r in cam.itertuples()]
    d.table("tab:cam", f"Grad-CAM statistics (seed 0; {int(cam[cam.domain == 'isic'].n.iloc[0])} ISIC test and "
                       f"{int(cam[cam.domain == 'pad'].n.iloc[0]):,} PAD images, each PAD image from the model that did "
                       "not see its patient). Accuracy is the plain accuracy on these images.",
            ["Model", "Domain", "Centre focus", "Peripheral", "Entropy", "IoU with baseline", "Accuracy"], rows,
            num_from=2)
    split = pd.read_csv(RESULT / "gradcam" / "cam_summary_by_correct.csv")
    pad_base = split[(split.domain == "pad") & (split.model == "baseline")].set_index("correct")
    edge = cam.set_index(["domain", "model"]).border_ratio
    d.p("Every model attends more to the image edges on smartphone images than on dermoscopy, the baseline most "
        f"(peripheral attention {edge[('pad', 'baseline')]:.2f} against {edge[('isic', 'baseline')]:.2f}, "
        f"{d.ref('tab:cam')}). On smartphone images it is largest where the baseline is wrong: "
        f"{pad_base.loc[False].border_ratio:.2f} against {pad_base.loc[True].border_ratio:.2f} when it is right, centre "
        f"focus {pad_base.loc[False].center_ratio:.2f} against {pad_base.loc[True].center_ratio:.2f}. This is a "
        "correlation, not proof that background causes the errors. DANN concentrates on the centre but still classifies "
        "poorly: looking at the right place is not enough. The examples "
        f"({d.ref('fig:camex')}) show lesions attended to correctly but misclassified, and maps that drift to pen marks "
        "or skin around the lesion.")
    d.figure("fig:camex", "Grad-CAM on smartphone images (columns: models; blue: evidence for the predicted class, white "
                          "line: 60% of the maximum). Rows: a typical nevus, a basal cell carcinoma with pen marks, a "
                          "red basal cell carcinoma and a melanoma.",
             example_rows("examples_pad.png", [0, 5, 8, 9]))

    # ---- features ------------------------------------------------------------------------------
    d.heading(2, "Do the methods align the two domains?")
    dist = pd.read_csv(RESULT / "features" / "feature_distance.csv")
    d.table("tab:adist", "Separability of ISIC and PAD features (seed 0; logistic regression, 5-fold).",
            ["Model", "Domain classifier accuracy", "Proxy A-distance"],
            [[names.get(r.model, r.model), f"{r.domain_classifier_acc:.2f}",
              f"{r.proxy_a_distance:.2f} ± {r.proxy_a_distance_sd:.2f}"] for r in dist.itertuples()])
    d.p("DANN does exactly what it is designed to do: the domains become much harder to separate "
        f"({d.ref('tab:adist')}, {d.ref('fig:tsne')}). Yet it classifies worse than the baseline, while fine-tuned "
        "models improve with almost unchanged separability. Domain invariance by itself is therefore neither necessary "
        "nor sufficient here.")
    d.figure("fig:tsne", "t-SNE of the pooled features of ISIC test (blue) and PAD fold 0 (orange) images. From left to "
                         "right: baseline, smartphone augmentation, fine-tuning (k = 20), augmentation plus "
                         "fine-tuning (k = 50) and DANN; the domain-classifier accuracy and proxy A-distance printed "
                         "above each panel are those of " + d.ref("tab:adist") + ".",
             RESULT / "features" / "fig_tsne_domains.png")

    # ---- gate ----------------------------------------------------------------------------------
    d.heading(2, "Rejecting photos without a skin lesion (RQ6)", label="sec:gate-results")
    test = f.gate["test"]
    kinds = [("pad", "PAD-UFES-20 lesions", True), ("milk_clinical", "MILK10k clinical lesions", True),
             ("milk_dermoscopy", "MILK10k dermoscopy lesions", True), ("hand", "hands", False),
             ("hand_patch", "skin patches of hands", False), ("face", "faces", False),
             ("face_patch", "skin patches of faces", False), ("skin_patch", "skin next to moles", False),
             ("object", "COCO everyday photos", False), ("imagenette", "Imagenette (never seen)", False),
             ("flowers", "flowers (never seen)", False)]
    d.table("tab:gate", f"Lesion gate on its test images (threshold {f.gate['threshold']}).",
            ["Pictures", "Should be", "Images", "Accepted", "Correct decisions"],
            [[label, "accepted" if lesion else "rejected", f"{test[k]['n']:,}", f"{test[k]['accepted']:.1%}",
              f"{test[k]['accepted'] if lesion else 1 - test[k]['accepted']:.1%}"] for k, label, lesion in kinds],
            num_from=2, widths=["34%", "14%", "14%", "16%", "22%"])
    energy, msp = f.energy["energy"], f.energy["msp"]
    d.table("tab:ood", "The gate against rejection with the classifier's own scores, thresholds set to accept 95% of "
                       "lesion photos (energy, softmax confidence).",
            ["Method", "Imagenette rejected", "Flowers rejected", "AUROC (lesion vs. not)"], [
        ["Maximum softmax probability", f"{1 - msp['ood']['imagenette']['accepted']:.0%}",
         f"{1 - msp['ood']['flowers']['accepted']:.0%}", f"{msp['auroc']:.2f}"],
        ["Energy score", f"{1 - energy['ood']['imagenette']['accepted']:.0%}",
         f"{1 - energy['ood']['flowers']['accepted']:.0%}", f"{energy['auroc']:.2f}"],
        ["Lesion gate", f"{1 - test['imagenette']['accepted']:.1%}", f"{1 - test['flowers']['accepted']:.1%}", "–"],
    ])
    d.p("The classifier's own scores let most unrelated pictures through, because a network trained only on lesions has "
        "no reason to be unsure about other images. The separate gate rejects them, including two kinds of pictures it "
        f"never saw in training. On its test split it accepted every lesion photo; the hardest negatives are flowers "
        f"({1 - test['flowers']['accepted']:.1%} rejected) and smooth skin next to moles. These numbers come from the "
        "same sources as the training pictures (except the two unseen kinds), so they are likely optimistic for "
        "arbitrary phone photos.")

    # ---- degradations ----------------------------------------------------------------------------
    degradations(d, f)

    # ---- resampling ------------------------------------------------------------------------------
    d.heading(2, "Why the resize matters", label="sec:resampling-results")
    r = f.resampling
    d.p("A zone plate, whose spatial frequency grows from the centre outwards, was shrunk from 1024 to 256 pixels by "
        "four methods. Beyond the radius where the new grid can still represent the pattern, an ideal resize gives flat "
        f"grey; the remaining variation is aliasing ({d.ref('fig:resampling')}). Without anti-aliasing the false rings "
        f"keep a standard deviation of {r['bilinear, no anti-aliasing']:.2f}–{r['nearest']:.2f}; Pillow's widened "
        f"bicubic filter reduces it to {r['bicubic, anti-aliased']:.3f}. On skin photos the same effect would turn fine "
        "texture and hairs into patterns that depend on the camera resolution, a domain shift created by the software.")
    d.figure("fig:resampling", "Zone plate reduced four times by four methods; the number is the standard deviation of "
                               "the aliasing pattern (0 = none).", FIGURES / "fig_resampling.png")

    # ---- cost -----------------------------------------------------------------------------------
    d.heading(2, "Execution time, memory and size")
    b = f.bench
    minutes = tr["median"]
    ft = [v for k, v in minutes.items() if k.startswith("ft_")]
    rows = []
    for key, name in (("gate", "Lesion gate"), ("classifier", "Classifier + CAM")):
        x = b["models"][key]
        rows.append([name, f"{x['parameters'] / 1e6:.2f} M", f"{x['macs'] / 1e6:.0f} M", f"{x['file_mb']:.1f} MB",
                     f"{x['load_ms']:.0f} ms", f"{x['median_ms']:.1f} / {x['p90_ms']:.1f} ms",
                     f"+{x['memory_added_mb']:.0f} MB"])
    d.table("tab:cost", f"Cost of the two models with ONNX Runtime on the laptop CPU ({x['runs']} runs).",
            ["Model", "Parameters", "Multiply-adds", "File", "Load", "Median / 90th pct.", "Memory"], rows)
    d.p(f"Preparing a {b['preprocessing_photo'][0]}×{b['preprocessing_photo'][1]} JPEG takes "
        f"{b['preprocessing_ms']:.0f} ms with the Python code. {apk_breakdown(b['apk_mb'])} Training one model takes a "
        "median of "
        f"{minutes['baseline']:.1f} minutes (baseline), {minutes['smartphone_aug']:.1f} (augmentation), "
        f"{minutes['dann']:.1f} (DANN) and {min(ft):.1f}–{max(ft):.1f} (fine-tuning). On the Android emulator used for "
        "testing, one photo took tens of seconds; an emulator is far slower than a phone, and the time on a physical "
        "phone has not been measured.")

    # ---- deployment ------------------------------------------------------------------------------
    d.heading(2, "Deployment checks and processing stages")
    info = read_json(ROOT / "mobile" / "assets" / "model" / "model_info.json")
    checks = info["export_checks"]
    ev = info["evaluation"]
    pictures = [x for x in checks["inputs"] if x["kind"] == "picture"]
    noise = [x for x in checks["inputs"] if x["kind"] == "noise"]
    on_pictures = max(max(x["probabilities"], x["cam"]) for x in pictures)
    on_noise = max(x["probabilities"] for x in noise)
    d.p(f"The application's classifier is the recipe '{info['recipe_label']}' retrained on all "
        f"{info['deployment_training_images']:,} PAD-UFES-20 images, so it has no test set of its own; its expected "
        f"performance is that of the recipe in cross-validation (balanced accuracy {ev['balanced_accuracy']:.3f}). On "
        f"test pictures the exported file differs from PyTorch by at most {_sci(on_pictures)} (probabilities for random "
        f"noise: {_sci(on_noise)}), and its built-in preprocessing differs from the evaluation code by at most "
        f"{_sci(checks['max_abs_diff_wrapper_vs_evaluation'])}. For this file the PyTorch reference was rebuilt from the "
        "weights stored in the file. At start the application repeats a stored test and shows 'self-check passed'.")
    d.p(f"{d.ref('fig:stages')} follows pictures through the stages. The two smartphone photos were part of the training "
        "data of the application's model, so only the dermoscopic rows show behaviour on unseen images.")
    d.figure("fig:stages", "Stages: input (256 px), network input (224 px), 7×7 class activation map of the top class and "
                           "heatmap; the textured non-lesion is stopped by the gate. The same pictures and models as "
                           "result/robustness/fig_app_stages.png, in a wider layout (ceng471/tools/figures.py).",
             FIGURES / "fig_app_stages_wide.png")


def _sci(v: float) -> str:
    """1.3·10⁻⁵ style, rounded up so that "at most" stays true."""
    exponent = int(np.floor(np.log10(v)))
    mantissa = np.ceil(v / 10.0 ** exponent * 10) / 10
    if mantissa >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"{mantissa:.1f}·10<sup>{exponent}</sup>".replace("<sup>-", "<sup>−")


def apk_breakdown(total_mb: float) -> str:
    """Where the size of the release APK goes, read from the file itself."""
    apk = ROOT / "release" / "skin-lesion-classifier-arm64-v8a.apk"
    if not apk.exists():
        return f"The release APK is {total_mb:.0f} MB."
    with zipfile.ZipFile(apk) as z:
        size = lambda *names: sum(i.compress_size for i in z.infolist() if i.filename.endswith(names)) / 1e6  # noqa: E731
        runtime, models = size("libonnxruntime.so"), size("skin_lesion.onnx", "gate.onnx")
        flutter = size("libflutter.so", "libapp.so")
    return (f"The release APK is {total_mb:.0f} MB: ONNX Runtime {runtime:.0f} MB, the two models {models:.0f} MB, "
            f"Flutter and the app code {flutter:.0f} MB.")


def pad_confusion_row(run: str, true_class: str) -> dict:
    """For the images of one class: the share predicted as each class, pooled over the seeds."""
    c = CLASSES.index(true_class)
    predicted = np.concatenate([p.argmax(1)[y == c] for y, p in (pad_predictions(run, s) for s in SEEDS)])
    return {name: float(np.mean(predicted == i)) for i, name in enumerate(CLASSES)}


# ------------------------------------------------------------------------------------------- degradations
def degradations(d: Doc, f):
    s = f.stability
    d.heading(2, "Robustness to common image degradations", label="sec:robustness-results")
    d.p(f"Phone photos can be noisy, blurred, dull, badly lit or taken from too far. Following the idea of corruption "
        f"benchmarks {d.cite('hendrycks')}, 11 degradations were applied at three levels ({d.ref('tab:degradations')}, "
        f"{d.ref('fig:degradations')}) with NumPy and Pillow code in domainshift/robustness.py.")
    fmt = lambda v: f"{v:g}"  # noqa: E731
    d.table("tab:degradations", "Degradations and their three levels.",
            ["Degradation", "Parameter", "Mild", "Medium", "Severe"],
            [[x["label"], x["meaning"]] + [fmt(v) for v in x["levels"]] for x in s["degradations"].values()],
            num_from=2, widths=["22%", "42%", "12%", "12%", "12%"])
    d.figure("fig:degradations", "One smartphone image under every degradation and level (labels: parameter value; "
                                 "the same image and code as result/robustness/fig_degradations.png, in a wider layout).",
             FIGURES / "fig_degradations_wide.png")
    conditions = {(c["degradation"], c["level"]): c for c in s["conditions"]}
    clean = conditions[("clean", 0)]
    d.p(f"The two models of the application were run on {s['n_lesions']} lesion images ({s['n_per_source']['isic']} "
        f"ISIC test images and {s['n_per_source']['pad']} PAD-UFES-20 images) and {s['n_negatives']} synthetic non-lesions "
        "under every condition. This measures only <b>how much the outputs change</b>: the images are small crops taken "
        "from the Grad-CAM example figures and enlarged to 256 pixels, and the smartphone ones were in the model's "
        f"training data, so no accuracy is reported. {d.ref('fig:stability')} shows that cluttered background, noise, "
        "low contrast and under-exposure change the predicted class most often, while uneven light and colour casts "
        "matter little. When the picture covers only 55% of the width and clutter surrounds it, the gate accepts only "
        f"{conditions[('clutter', 2)]['lesions_accepted_by_gate']:.0%} of the lesion images, and none at 40%: the lesion "
        "must be photographed close up. The synthetic non-lesions were rejected by the gate under every condition, while "
        "the energy score "
        f"accepted all of them even without degradation (and only {clean['lesions_accepted_by_energy']:.0%} of the clean "
        "lesions).")
    d.figure("fig:stability", "Share of the 24 lesion images whose predicted class does not change (left) and that the "
                              "gate still accepts (right).", RESULT / "robustness" / "fig_stability.png")
    held_out = RESULT / "robustness" / "robustness.json"
    if held_out.exists():
        _held_out(d, read_json(held_out), s)
    else:
        d.p("An accuracy evaluation of the degradations on the held-out PAD-UFES-20 folds, using the study's checkpoints, "
            "is prepared (colab_robustness.ipynb) but was not part of these results.")


def _held_out(d: Doc, data: dict, s: dict):
    recipes = {"baseline": "Baseline", "smartphone_aug": "Smartphone aug.", "ft_baseline_kall": "Fine-tune (all)",
               "ft_smartphone_aug_kall": "Aug + fine-tune (all)"}
    values = {r: {(c["degradation"], c["level"]): c["balanced_acc"] for c in data["recipes"][r]} for r in recipes
              if r in data["recipes"]}
    rows = [["No degradation"] + [f"{v[('clean', 0)]:.3f}" for v in values.values()]]
    rows += [[x["label"]] + [" / ".join(f"{v[(name, level)]:.2f}" for level in (1, 2, 3)) for v in values.values()]
             for name, x in s["degradations"].items()]
    d.table("tab:heldout", f"Balanced accuracy on all {data['n_images']:,} PAD-UFES-20 images under each degradation "
                           f"(mild / medium / severe; seed {data['seed']}, fine-tuned models on unseen patients).",
            ["Degradation"] + [recipes[r] for r in values], rows, keep=False)


# ------------------------------------------------------------------------------------------- discussion
def discussion(d: Doc, f):
    m = f.methods
    base, k5 = m.loc["baseline"], m.loc["ft_baseline_k5"]
    d.heading(1, "Discussion", label="sec:discussion")
    d.heading(2, "What explains the results")
    d.ul(["<b>The gap is class-dependent.</b> The baseline still recognises most nevi but loses actinic keratoses and "
          "carcinomas, probably because in a phone photo these show scaly, red or crusted skin that looks very unlike "
          "their dermoscopic structures.",
          "<b>Augmentation helps partially.</b> It can imitate lighting, blur, noise, framing and the missing dermoscope "
          "vignette, but not the structures a dermatoscope makes visible under the skin surface, which phone photos lack.",
          "<b>Labels matter more than alignment.</b> Even five labelled images per class recover "
          f"{k5.gap_recovered_pct:.0f}% of the gap, while unsupervised alignment made things worse: with a different "
          "class mix, matching distributions is not the same as matching classes.",
          "<b>Source and target accuracy compete.</b> Fine-tuning on smartphone images alone forgets part of the "
          "dermoscopy knowledge."])
    d.heading(2, "Errors and difficult cases")
    d.ul(["SCC is confused with BCC and AK; the three are related and often look similar in a close-up.",
          f"Melanoma is rare in PAD-UFES-20 ({sum(f.data['pad']['counts']['MEL'])} images), so its estimates have wide "
          "intervals and its precision is low.",
          "Pen marks, hair, sun damage and several lesions in one picture draw the attention away or confuse the class.",
          "Lesions photographed from far away inside a busy scene are rejected by the gate rather than classified."])
    d.heading(2, "Trade-offs and bottlenecks")
    d.p("The main bottleneck is labelled smartphone data: every large improvement needed expert labels. Computation is "
        "not a bottleneck for inference (the classifier takes about "
        f"{f.bench['models']['classifier']['median_ms']:.0f} ms on a 2014 laptop CPU), and training the whole study took "
        f"{f.training['total_hours']:.0f} GPU-hours. A stricter gate would reject more non-lesions but also more real "
        "lesions, especially dark or distant ones; the threshold was chosen to keep lesions.")
    d.heading(2, "Limitations")
    d.ul(["Three seeds and no hyperparameter search; augmentation strengths were set by eye, not optimised.",
          "ISIC 2019 has no patient identifier, so its split is by lesion; a patient could appear in two splits.",
          "The label mapping is approximate (BKL), and the two test sets differ in class mix and in how diagnoses were "
          "confirmed, so the gap mixes appearance, population and labelling effects.",
          "No correction for multiple comparisons: small differences between methods should not be over-interpreted.",
          "PAD-UFES-20 comes from one university programme in Brazil; skin-tone and camera diversity were not analysed.",
          "The gate is evaluated mostly on images from the same collections as its training data.",
          "The application has only been tested on an emulator, and its model, trained on all of PAD-UFES-20, has no "
          "test set of its own. The system is not clinically validated and must not be used for diagnosis."])
    d.heading(2, "Possible improvements")
    d.p("Besides the future work of " + d.ref("sec:conclusion") + ": mix ISIC and smartphone images in fine-tuning, "
        "correct for the class mix when aligning, calibrate the probabilities and warn about dark or blurred photos.")


# ------------------------------------------------------------------------------------------- contributions
def contributions(d: Doc, f, t: dict):
    names = [todo(m["name"]) for m in t["members"]]
    d.heading(1, "Individual contributions and learning outcomes", label="sec:contrib")
    d.p(f"The work was divided between the two members: <b>Person 1</b> ({names[0]}) was responsible for the data, the "
        f"baseline and the in-domain evaluation; <b>Person 2</b> ({names[1]}) for the adaptation methods, the "
        "cross-domain results and the Grad-CAM analysis. Work beyond this agreed list (marked <i>additional</i>) was "
        "divided between both. Both members are expected to be able to explain every part of the project.")
    d.table("tab:categories", "Contributions by the categories of the course guidelines.",
            ["Category", "Person 1", "Person 2"], [list(c) for c in CATEGORIES], num_from=99,
            widths=["18%", "41%", "41%"], keep=False)
    for i, items in enumerate((PERSON_1, PERSON_2)):
        d.heading(2, f"Person {i + 1}: tasks and related parts of the project")
        d.ul([f"<b>{title}</b>{' <i>(additional)</i>' if extra else ''}. {text} <span class='small'>Parts: "
              f"<code>{files}</code></span>" for title, text, files, extra in items])
    d.heading(2, "Learning outcomes")
    if not t.get("learning_outcomes_confirmed"):  # set in team.json once both members have made the lists their own
        d.p(todo("[Each member: check, and rewrite in your own words, your learning outcomes before submitting.]"))
    for i in (1, 2):
        d.p(f"<b>Person {i}</b> ({names[i - 1]}):")
        d.ul(LEARNING[i])
