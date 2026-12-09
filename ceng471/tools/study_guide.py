"""Build the study guide, ceng471/study_guide/CENG471_Study_Guide.pdf: the project from zero to expert level.

    python ceng471/tools/study_guide.py

What was done, why, the keywords, worked examples, who did what and likely questions with answers. Numbers are read
from the result files; names come from ceng471/team.json. Same requirements as report.py.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import report  # noqa: E402
import report_method  # noqa: E402
import report_results  # noqa: E402
from common import (CENG, CLASSES, FIGURES, RESULT, Doc, build_pdf, example_rows, facts, table, team,  # noqa: E402
                    todo)
from contributions import CATEGORIES, PERSON_1, PERSON_2  # noqa: E402
from study_glossary import GLOSSARY  # noqa: E402
from study_questions import build_questions  # noqa: E402

OUT = CENG / "study_guide" / "CENG471_Study_Guide.pdf"
TITLE = "From zero to expert: the skin-lesion domain-shift project"

STYLE = """<style>
.kw { font: 8.6pt/1.6 'Segoe UI', Arial, sans-serif; margin: 2pt 0 9pt; text-align: left; }
.kw span { display: inline-block; background: #e9f1fb; border-radius: 7pt; padding: 0 5pt; margin: 0 2pt 1pt 0; }
.lead { font-size: 11.2pt; }
</style>"""

# where each contribution appears: title -> (report sections, slides)
WHERE = {
    "Dataset preparation": (["Datasets and preparation"], "5, 6"),
    "Label harmonisation": (["Label harmonisation"], "5"),
    "Patient-level splits": (["Splits and leakage control"], "6"),
    "Baseline CNN training on ISIC 2019": (["Classifier and source training"], "7"),
    "Evaluation script and in-domain results": (["Evaluation metrics and uncertainty",
                                                 "Domain gap of the baseline (RQ1)"], "7, 8"),
    "Confidence intervals": (["Evaluation metrics and uncertainty"], "7"),
    "Experiment pipeline and reproducibility": (["Architecture and directory structure"], "–"),
    "Training preprocessing on the phone": (["Image representation and preprocessing", "Why the resize matters"], "6"),
    "Lesion gate (data and training)": (["Rejecting photos without a lesion",
                                         "Rejecting photos without a skin lesion (RQ6)"], "14"),
    "Robustness and cost measurements": (["Robustness to common image degradations",
                                          "Execution time, memory and size"], "15"),
    "Smartphone-style augmentation": (["Smartphone-style augmentation", "Comparison of the methods (RQ2)"], "9"),
    "Fine-tuning experiments": (["Fine-tuning on the target domain",
                                 "Fine-tuning on a few labelled smartphone images (RQ3)"], "9, 11"),
    "DANN implementation": (["Domain-adversarial training (DANN)", "Domain-adversarial training (RQ4)"], "10, 12"),
    "Cross-domain results": (["Comparison of the methods (RQ2)", "Precision, recall, F1 and AUROC per class"], "11"),
    "Grad-CAM analysis": (["Explaining predictions: Grad-CAM and CAM", "Where the models look: Grad-CAM (RQ5)"], "13"),
    "Feature-space analysis": (["Comparing feature distributions", "Do the methods align the two domains?"], "12"),
    "Model export": (["Deployment on Android", "Deployment checks and processing stages"], "16"),
    "Android application": (["Deployment on Android", "Installation, running and a worked example"], "16, 17"),
    "Rejection of unrelated photos": (["Rejecting photos without a lesion"], "14"),
    "APK build, device tests and user guide": (["Installation, running and a worked example"], "16, 17"),
}


def keywords(d: Doc, *words: str):
    d.raw('<p class="kw"><b>Keywords:</b> ' + " ".join(f"<span>{w}</span>" for w in words) + "</p>")


def step(d: Doc, title: str, what: str, why: str, how: str, result: str, words: list[str]):
    d.heading(2, title)
    d.p(f"<b>What.</b> {what}")
    d.p(f"<b>Why.</b> {why}")
    d.p(f"<b>How, and where in the code.</b> {how}")
    if result:
        d.p(f"<b>Result.</b> {result}")
    keywords(d, *words)


def report_section_numbers(f, t) -> dict:
    """Section numbers of the course report, so that the guide can point to them."""
    d = Doc()
    report.introduction(d, f)
    report.related_work(d, f)
    report_method.methodology(d, f)
    report_method.datasets(d, f)
    report_method.implementation(d, f)
    report_results.experiments(d, f)
    report_results.discussion(d, f)
    report_results.contributions(d, f, t)
    return {title: number for _, number, title, _ in d.headings}


# ------------------------------------------------------------------------------------------ part 1
def story(d: Doc, f):
    m = f.methods
    base, full = m.loc["baseline"], m.loc["ft_smartphone_aug_kall"]
    d.heading(1, "The story in five minutes (level 1)")
    d.p("Doctors often look at a skin spot through a <b>dermatoscope</b>: a magnifying lens with its own light, pressed "
        "close to the skin. Large public collections of such images exist, and computer programs learn from them. A "
        "patient at home, however, has only a <b>phone camera</b>. The question of this project is simple: <i>if a "
        "program learns from dermatoscope images, how well does it work on phone photos, and what can we do to make it "
        "work better?</i>", cls="lead")
    d.p("An everyday comparison: someone who learned to recognise birds only from sharp studio photographs will struggle "
        "with a blurry picture taken from a window. The bird is the same, but the picture is not. In machine learning "
        "this is called <b>domain shift</b>.")
    d.heading(2, "What we built")
    d.ul(["A study: train a network on dermoscopy (ISIC 2019), measure it on phone photos (PAD-UFES-20), try three ways "
          "to close the gap (phone-like augmentation, fine-tuning, DANN) and analyse where the network looks.",
          "A second small network that refuses photos without a skin lesion (a hand, a face, a flower).",
          "An Android app that runs both networks on the phone and shows the result with a heatmap."])
    d.heading(2, "The six diagnoses")
    d.table("tab:classes", "The classes shared by the two datasets.", ["Code", "Name", "In plain words", "Kind"], [
        ["AK", "actinic keratosis", "rough, scaly patch from sun damage; can turn into SCC", "pre-cancerous"],
        ["BCC", "basal cell carcinoma", "the most common skin cancer; rarely spreads", "cancer"],
        ["MEL", "melanoma", "cancer of the pigment cells; the most dangerous", "cancer"],
        ["NV", "melanocytic nevus", "an ordinary mole", "benign"],
        ["SCC", "squamous cell carcinoma", "skin cancer of the outer skin cells; can spread", "cancer"],
        ["BKL", "benign keratosis", "harmless warty or pigmented spot (e.g. seborrheic keratosis)", "benign"],
    ], num_from=99, widths=["8%", "22%", "52%", "18%"])
    d.heading(2, "The answer in numbers")
    d.table("tab:headline", "The main results (balanced accuracy: 1.0 is perfect, 0.17 is guessing one class).",
            ["Situation", "Balanced accuracy"], [
        ["Trained on dermoscopy, tested on dermoscopy", f"{base.isic_test_ba:.3f}"],
        ["The same model on phone photos", f"{base.ba:.3f}"],
        ["With phone-style augmentation (still no phone data)", f"{m.loc['smartphone_aug'].ba:.3f}"],
        ["Augmentation, then fine-tuned with 50 labelled phone photos per class", f"{m.loc['ft_smartphone_aug_k50'].ba:.3f}"],
        ["Augmentation, then fine-tuned with all labelled photos of the training folds", f"{full.ba:.3f}"],
        ["DANN (adaptation without labels)", f"{m.loc['dann'].ba:.3f}"],
    ])
    d.figure("fig:pipeline", "The whole project at a glance.", report_method.pipeline_diagram())


# ------------------------------------------------------------------------------------------ part 2
def foundations(d: Doc, f):
    d.heading(1, "Foundations from zero (level 2)", flow=True)
    d.p("Read this part if a word in the project is new to you. Each section ends with its keywords; all keywords are "
        "defined again in the glossary at the end.")

    d.heading(2, "A picture is a table of numbers")
    d.p("A digital image is a grid of small squares, <b>pixels</b>. A colour pixel has three values, red, green and blue "
        "(<b>RGB</b>), each stored in one byte: 0 (none) to 255 (full). An image of height H and width W is therefore an "
        "array of H×W×3 numbers; a 4032×3024 phone photo has about 36 million of them. Programs call such a block of "
        "numbers a <b>tensor</b>. Before a network sees an image, the values are usually divided by 255 and then "
        "<b>normalised</b>: from every channel the mean of a large reference set (ImageNet) is subtracted and the result "
        "divided by its standard deviation, so that the inputs look like the ones the pretrained network learned from.")
    d.p("<b>EXIF orientation:</b> phones often store a photo sideways and add a tag saying how to turn it. Ignoring the "
        "tag would feed the network rotated pictures.")
    keywords(d, "pixel", "RGB channel", "uint8", "tensor", "normalisation", "EXIF orientation")

    d.heading(2, "Resizing, interpolation and aliasing")
    d.p("The networks need a fixed small input (here 224×224), so big photos must be shrunk. A new pixel falls between old "
        "ones, and its value is estimated from its neighbours: this is <b>interpolation</b>. <b>Nearest neighbour</b> "
        "copies the closest pixel, <b>bilinear</b> mixes the 2×2 neighbours linearly, <b>bicubic</b> uses 4×4 neighbours "
        "with a smooth cubic weight function.")
    d.p("When shrinking, fine details (hairs, skin texture) can be finer than the new grid can show. If they are simply "
        "sampled, they reappear as false patterns: <b>aliasing</b>. The cure is a <b>low-pass filter</b> before sampling "
        "that removes the too-fine detail: <b>anti-aliasing</b>. The rule behind this is the sampling theorem: a pattern "
        "can only be represented if it has fewer than half a cycle per pixel (the <b>Nyquist limit</b>). Pillow does "
        "both jobs in one step by stretching the bicubic weight function by the shrink factor, so every output pixel "
        "averages all input pixels it covers.")
    d.figure("fig:zone", "A test pattern whose rings get finer towards the edge, shrunk four ways. False rings are "
                         "aliasing; the number is how much of it remains.", FIGURES / "fig_resampling.png")
    keywords(d, "resampling", "bilinear", "bicubic", "aliasing", "anti-aliasing", "low-pass filter", "Nyquist limit",
             "zone plate")

    d.heading(2, "Filters, noise, colour and compression")
    d.ul(["<b>Convolution:</b> slide a small weight table (kernel) over the image and replace each pixel by the weighted "
          "sum of its neighbours. A <b>Gaussian</b> kernel blurs (like a bad focus), a line-shaped kernel imitates "
          "<b>motion blur</b>. A Gaussian is <b>separable</b>: one horizontal and one vertical pass cost 2k operations "
          "per pixel instead of k².",
          "<b>Noise:</b> random changes of pixel values. Cameras have a constant read noise and shot noise that grows with "
          "brightness.",
          "<b>Colour and light:</b> multiplying a channel imitates a wrong <b>white balance</b>; brightness and contrast "
          "scale the values around zero or around the mean; <b>gamma</b> raises values to a power and mainly changes the "
          "mid-tones.",
          "<b>JPEG:</b> the image is converted to brightness and colour (YCbCr), colour is stored at half resolution, every "
          "8×8 block is turned into frequencies with the <b>discrete cosine transform</b> (DCT), and these are rounded "
          "more or less coarsely (<b>quantisation</b>) according to the quality setting. Coarse rounding creates the "
          "typical blocky artefacts."])
    keywords(d, "convolution", "kernel", "Gaussian blur", "separable filter", "sensor noise", "white balance", "gamma",
             "YCbCr", "DCT", "quantisation")

    d.heading(2, "Geometry and morphology")
    d.p("An <b>affine transform</b> rotates, mirrors, scales and shifts an image with one 2×3 matrix. <b>Morphology</b> "
        "works on black-and-white masks: <b>dilation</b> grows the white regions by one pixel. <b>Morphological "
        "reconstruction</b> repeats: dilate a seed, then keep only the part inside a mask, until nothing changes. The "
        "result is exactly the part of the mask that is connected to the seed. We use it to find the black ring around a "
        "dermoscopy image without touching dark spots in the middle.")
    keywords(d, "affine transform", "dilation", "structuring element", "morphological reconstruction", "connectivity")

    d.heading(2, "Learning from examples")
    d.p("A model has millions of adjustable numbers (<b>weights</b>). Training shows it images with known answers, "
        "measures how wrong its answer is (the <b>loss</b>), computes how each weight affects the loss "
        "(<b>backpropagation</b>) and nudges every weight in the direction that lowers it (<b>gradient descent</b>). The "
        "step size is the <b>learning rate</b>. Images are processed in small groups (<b>batches</b>); one pass over all "
        "of them is an <b>epoch</b>.")
    d.p("A model can memorise its training images instead of learning general rules: <b>overfitting</b>. Against it: more "
        "variety (<b>augmentation</b>, random changes of the training images), <b>dropout</b> (randomly switching off "
        "features), <b>weight decay</b> (keeping weights small), and choosing the model on a separate <b>validation set</b>. "
        "A <b>test set</b> that played no role in any choice gives the honest result.")
    d.p("Our loss is the <b>cross-entropy</b>: minus the logarithm of the probability given to the correct class. Rare "
        "classes get a larger weight, so that the model cannot ignore them.")
    keywords(d, "weights", "loss", "gradient descent", "backpropagation", "learning rate", "batch", "epoch",
             "overfitting", "augmentation", "dropout", "weight decay", "cross-entropy", "class weights")

    d.heading(2, "Convolutional networks and transfer learning")
    d.p("A <b>convolutional neural network (CNN)</b> is a stack of convolutions whose kernels are learned. Early layers "
        "react to edges and colours, later layers to larger shapes. Each layer produces <b>feature maps</b>: images that "
        "say where a pattern occurs. In our network the last feature maps are 1280 channels of 7×7 values. <b>Global "
        "average pooling</b> reduces each map to its mean (1280 numbers), and a linear layer turns them into one score "
        "per class, the <b>logits</b>. The <b>softmax</b> turns logits into probabilities that sum to 1.")
    d.p("<b>EfficientNet-B0</b> is small and accurate because it uses <b>depthwise separable convolutions</b> (filter each "
        "channel on its own, then mix channels with 1×1 convolutions, about 8–9 times cheaper for 3×3 kernels) and "
        "<b>squeeze-and-excitation</b> blocks that weigh channels by their importance. <b>MobileNetV3-Small</b>, used for "
        "the lesion gate, is an even smaller network of the same family.")
    d.p("Training a CNN from nothing needs millions of images. <b>Transfer learning</b> starts from weights learned on "
        "<b>ImageNet</b> (about 1.3 million everyday photos in 1,000 classes) and continues on the new task.")
    keywords(d, "CNN", "feature map", "global average pooling", "logit", "softmax", "EfficientNet", "MobileNetV3",
             "depthwise separable convolution", "squeeze-and-excitation", "transfer learning", "ImageNet")

    d.heading(2, "Judging a classifier")
    d.p("The <b>confusion matrix</b> counts, for each true class (row), what the model answered (column). For one class: "
        "<b>recall</b> (sensitivity) is the share of its images that were found; <b>precision</b> is the share of the "
        "images called that class that really are; <b>F1</b> combines both. <b>Accuracy</b> is the share of all correct "
        "answers and is misleading when classes are unbalanced. <b>Balanced accuracy</b> is the mean recall over classes. "
        "<b>AUROC</b> asks: if we take one image of the class and one of another, how often does the model give the first "
        "a higher score? (0.5 = chance, 1 = perfect).")
    d.p("A result measured on a limited sample is uncertain. A <b>95% confidence interval</b> says how much it could vary "
        "if we had other images of the same kind. We estimate it with the <b>bootstrap</b>: draw the test set again with "
        "replacement many times and see how the metric varies. Several photos of one patient are alike, so we draw whole "
        "patients (<b>cluster bootstrap</b>). <b>Data leakage</b>, for example the same patient in training and test, "
        "makes results look better than they are.")
    keywords(d, "confusion matrix", "precision", "recall", "F1", "balanced accuracy", "AUROC", "confidence interval",
             "cluster bootstrap", "data leakage")

    d.heading(2, "Domain shift and adaptation")
    d.p("The data a model learned from is its <b>source domain</b> (here: dermoscopy); where it is used is the <b>target "
        "domain</b> (phone photos). The difference can be in appearance (<b>covariate shift</b>: light, scale, camera) or "
        "in how often each class occurs (<b>label shift</b>). Ways to adapt:")
    d.ul(["<b>Augmentation:</b> make the source images look like target images. Needs no target data.",
          "<b>Fine-tuning:</b> continue training on some labelled target images.",
          "<b>Unsupervised domain adaptation:</b> use unlabeled target images, for example <b>DANN</b>, which forces the "
          "features of both domains to look alike."])
    keywords(d, "source domain", "target domain", "covariate shift", "label shift", "domain adaptation",
             "fine-tuning", "unsupervised", "DANN")

    d.heading(2, "Looking inside a model")
    d.ul(["<b>Class activation map (CAM)</b> and <b>Grad-CAM</b>: a coarse map of which image regions raised the score of "
          "a class.",
          "<b>t-SNE:</b> places high-dimensional feature vectors on a 2-D plot so that similar ones are close. Good for "
          "seeing groups; distances between far groups mean little.",
          "<b>Proxy A-distance:</b> how well a simple classifier can tell which domain a feature vector comes from "
          "(0 = not at all, 2 = perfectly).",
          "<b>Out-of-distribution (OOD) detection:</b> noticing that an input is unlike the training data, for example with "
          "the largest softmax probability or the <b>energy score</b> of the logits."])
    keywords(d, "CAM", "Grad-CAM", "t-SNE", "proxy A-distance", "out-of-distribution", "energy score")

    d.heading(2, "Putting a model on a phone")
    d.p("A trained PyTorch model is exported to <b>ONNX</b>, a common file format for networks, and executed on the "
        "phone by <b>ONNX Runtime</b>. The app is written with <b>Flutter</b> (language Dart) and packaged as an "
        "<b>APK</b>. The phone must prepare pictures exactly as the training code did; any difference is a new, "
        "self-made domain shift. A <b>parity check</b> runs a stored input on the phone and compares the outputs with "
        "the ones Python computed.")
    keywords(d, "ONNX", "ONNX Runtime", "Flutter", "APK", "parity check", "on-device inference")


# ------------------------------------------------------------------------------------------ part 3
def walkthrough(d: Doc, f):
    m = f.methods
    base, aug, dann = m.loc["baseline"], m.loc["smartphone_aug"], m.loc["dann"]
    k5, k50 = m.loc["ft_smartphone_aug_k5"], m.loc["ft_smartphone_aug_k50"]
    full = m.loc["ft_smartphone_aug_kall"]
    gap = f.gap.loc["Balanced accuracy"]
    isic, pad = f.data["isic"], f.data["pad"]
    nv = CLASSES.index("NV")
    nv_true = sum(pad["counts"]["NV"]) / pad["n_images"]
    gate = f.gate["summary"]
    test = f.gate["test"]
    b = f.bench
    d.heading(1, "The project step by step (level 3)", flow=True)
    d.p("Each step says what was done, why, where it is in the code and what came out, in the order the project "
        "was built.")

    step(d, "Getting and checking the data",
         f"ISIC 2019 ({isic['n_images']:,} dermoscopy images after keeping the six classes) and PAD-UFES-20 "
         f"({pad['n_images']:,} phone photos of {pad['n_groups']:,} patients) were obtained on Google Colab; a script "
         "lists their files and columns before anything else is done.",
         "ISIC is the standard large dermoscopy collection; PAD-UFES-20 is a public set of real phone photos with biopsy-"
         "confirmed cancers. Both allow research use (ISIC non-commercial).",
         "<code>scripts/inspect_datasets.py</code>; loaders <code>load_isic</code> and <code>load_pad</code> in "
         "<code>domainshift/prepare.py</code>. ISIC labels come from a one-hot table, PAD labels from metadata.csv.",
         "", ["ISIC 2019", "PAD-UFES-20", "HAM10000", "metadata", "licence"])

    step(d, "Making the two label sets agree",
         "Six shared classes: PAD's ACK becomes AK, NEV becomes NV, SEK becomes BKL; ISIC's dermatofibroma, vascular and "
         "unknown classes are removed.",
         "A model can only be tested on classes that exist in both sets with the same meaning. Without this the numbers "
         "of the two domains could not be compared.",
         "<code>domainshift/labels.py</code>: the mapping tables and <code>normalize_label</code>.",
         "The match is approximate: ISIC BKL also contains solar lentigo and lichen-planus-like keratosis, PAD SEK only "
         "seborrheic keratosis.", ["label harmonisation", "class mapping", "ground truth"])

    step(d, "Splitting by patient and lesion",
         "PAD-UFES-20 in five folds by patient; ISIC 2019 in 70% training, 10% validation, 20% test by lesion. Both are "
         "stratified so that every part has all classes.",
         "Two photos of one person look alike. If one is in training and the other in test, the model can recognise the "
         "person instead of the disease and the test result is too good (leakage).",
         "<code>group_folds</code> and <code>assign_isic_splits</code> (scikit-learn StratifiedGroupKFold, seed 42); the "
         "code stops if a group is in two parts.",
         f"No group is in two parts. ISIC has no patient identifier, so a patient with several lesions could still be "
         f"on both sides; {isic['images_without_lesion_id']:,} images without a lesion id are their own group.",
         ["stratified split", "group k-fold", "data leakage", "patient-level", "out-of-fold"])

    step(d, "Preparing every image the same way",
         "Turn upright (EXIF), take the centre square, shrink with anti-aliased bicubic resampling to 256×256, store once "
         "as bytes; at the network, resize bilinearly to 224×224 and normalise.",
         "All experiments then see identical pixels, training does not decode JPEG files again, and the same steps can be "
         "repeated on the phone.",
         "<code>_load_resize</code> and <code>build_cache</code> in <code>prepare.py</code>; on the phone "
         "<code>mobile/lib/src/preprocess.dart</code>, a Dart port of Pillow's resampling.",
         f"On a zone plate the anti-aliased filter leaves {f.resampling['bicubic, anti-aliased']:.3f} of the false "
         f"pattern, plain bilinear {f.resampling['bilinear, no anti-aliasing']:.3f}. The Dart port gives byte-identical "
         "results on the PNG test images.",
         ["centre crop", "anti-aliasing", "bicubic", "image cache", "preprocessing parity"])

    step(d, "Training the baseline",
         "EfficientNet-B0 with ImageNet weights, six outputs, trained on the ISIC training split with square-root class "
         "weights, AdamW (3·10<sup>−4</sup>), one warm-up epoch and cosine decay, 15 epochs, three seeds.",
         "It is the reference: every later number is compared with it. EfficientNet-B0 is accurate for its size and small "
         "enough for a phone.",
         "<code>Classifier</code> in <code>models.py</code>, training loop <code>fit</code> in <code>engine.py</code>, "
         "command <code>train.py</code>. The best epoch is chosen on the ISIC <i>validation</i> split only.",
         f"Balanced accuracy {base.isic_test_ba:.3f} on the ISIC test split.",
         ["baseline", "transfer learning", "class weights", "AdamW", "cosine schedule", "checkpoint selection"])

    step(d, "Deciding how to measure",
         "Balanced accuracy as the main number, with macro-F1, per-class precision, recall and AUROC; 95% intervals from "
         "a cluster bootstrap (1,000 resamples of patients or lesions); paired differences between methods; means over "
         "three seeds.",
         "Plain accuracy rewards guessing the common class. Intervals tell whether a difference could be luck; pairing "
         "removes the noise that is the same for both methods.",
         "<code>metrics_from_cm</code> and <code>bootstrap_samples</code> in <code>metrics.py</code>; every run stores its "
         "predictions, so any metric can be recomputed.", "",
         ["balanced accuracy", "macro-F1", "AUROC", "cluster bootstrap", "paired comparison", "seeds"])

    step(d, "Measuring the domain gap",
         "The baseline is run on all phone photos, which it has never seen in any form.",
         "This answers the first research question: how much is lost.",
         "<code>evaluate.py</code> and <code>report.py</code> (package), outputs in <code>result/report/</code>.",
         f"{gap.in_domain:.3f} → {gap.cross_domain:.3f}, a gap of {gap.gap_abs:.3f} [{gap.gap_lo:.3f}, "
         f"{gap.gap_hi:.3f}]. Actinic keratosis and SCC are almost never recognised, and "
         f"{report_results.predicted_share('baseline')[CLASSES.index('MEL')]:.0%} of the photos are called melanoma.",
         ["domain gap", "in-domain", "cross-domain", "zero-shot"])

    step(d, "Imitating phone photos (augmentation)",
         "70% of the training images get a chain of operations: remove the black dermoscope ring and fill it with skin "
         "colour, frame the lesion more loosely, change colour, light and glare, blur, lower the resolution, add noise "
         "and JPEG artefacts.",
         "These are the visible differences between the two kinds of pictures that can be written as image operations. "
         "It needs no phone data, which is the cheapest situation.",
         "<code>augment.py</code>: <code>_surround_mask</code> (morphological reconstruction), <code>_fill_border</code>, "
         "<code>_smartphone_chain</code>, <code>jpeg_approx</code>. Everything runs on the GPU.",
         f"{base.ba:.3f} → {aug.ba:.3f} (+{aug.d_ba:.3f} [{aug.d_ba_lo:.3f}, {aug.d_ba_hi:.3f}]), dermoscopy accuracy "
         "unchanged. The effect differs between seeds.",
         ["data augmentation", "morphological reconstruction", "colour jitter", "blur", "sensor noise",
          "JPEG artefacts"])
    d.figure("fig:aug", "The augmentation stages on two dermoscopy images.", FIGURES / "fig_augmentation_stages.png")

    step(d, "Fine-tuning on a few labelled phone photos",
         "Continue training the baseline or the augmentation model on k = 5, 10, 20, 50 phone photos per class, or all of "
         "four patient folds; test on the fifth fold; repeat for all five folds.",
         "In practice a clinic can label a few photos. The k-curve shows how much each extra label is worth. Testing on "
         "unseen patients keeps it honest.",
         "<code>train.py --method finetune</code>, subsets from <code>sample_target_subset</code> in "
         "<code>data.py</code>; learning rate 5·10<sup>−5</sup>, 10 epochs, no target labels used to pick the epoch.",
         f"From the augmentation model: {k5.ba:.3f} with 5 per class, {k50.ba:.3f} with 50, {full.ba:.3f} with all "
         f"({full.gap_recovered_pct:.0f}% of the gap). Dermoscopy accuracy drops to about "
         f"{full.isic_test_ba:.2f}.",
         ["fine-tuning", "k-shot", "cross-validation", "forgetting", "learning curve"])

    step(d, "Adapting without labels (DANN)",
         "A second head, the domain discriminator, learns to tell dermoscopy features from phone features; a gradient-"
         "reversal layer makes the feature extractor fool it, with a strength λ that grows from 0 to 0.3.",
         "It needs only unlabeled phone photos, which are much easier to get than diagnoses.",
         "<code>grad_reverse</code>, <code>DomainDiscriminator</code> and <code>dann_lambda</code> in "
         "<code>models.py</code>; the training loop in <code>engine.py</code>.",
         f"Worse than the baseline: {dann.ba:.3f} ({dann.d_ba:+.3f} [{dann.d_ba_lo:+.3f}, {dann.d_ba_hi:+.3f}]); "
         f"{report_results.predicted_share('dann')[nv]:.0%} of phone photos are called nevus (true: {nv_true:.0%}). "
         "Likely reason: the class mix differs, so matching whole feature distributions mixes up classes. We did not "
         "test that explanation separately.",
         ["domain-adversarial", "gradient reversal layer", "discriminator", "λ schedule", "label shift"])
    d.figure("fig:dann", "DANN: the same features feed the diagnosis head and, reversed, the domain head.",
             report_method.dann_diagram())

    step(d, "Comparing all methods",
         "All methods on the same phone images with paired intervals, the share of the gap recovered and the accuracy "
         "left on dermoscopy.",
         "A fair table is the core of the study; the dermoscopy column shows the price of each gain.",
         "<code>domainshift/report.py</code>: <code>table_methods.csv</code>, <code>table_pairwise.csv</code> and the "
         "figures in <code>result/report/</code>.", "",
         ["gap recovered", "ablation", "paired difference", "source retention"])
    d.figure("fig:methods", "All methods; the line is the baseline on dermoscopy.", RESULT / "report" / "fig_methods.png")

    cam = table_cam()
    step(d, "Looking where the model looks (Grad-CAM)",
         "Heatmaps for every method on both domains, summarised by how much attention is at the centre and near the "
         "edges, how spread it is and how it overlaps with the baseline.",
         "Accuracy says that the model fails, not why. If it looks at the background, that hints at a reason.",
         "<code>gradcam.py</code>: <code>grad_cam</code>, <code>cam_stats</code>.",
         f"The baseline puts more attention near the edges on phone photos ({cam['pad']:.2f} against {cam['isic']:.2f}), "
         f"most when it is wrong ({cam['wrong']:.2f} against {cam['right']:.2f}). A correlation, not a proof.",
         ["explainability", "Grad-CAM", "CAM", "centre focus", "entropy", "IoU"])
    d.figure("fig:cam", "Grad-CAM on three phone photos (columns: models).", example_rows("examples_pad.png", [0, 8, 9]))

    step(d, "Checking whether the domains were aligned",
         "t-SNE plots and the proxy A-distance of the feature vectors of both domains.",
         "DANN is meant to make the two domains look alike; this checks whether it did, separately from accuracy.",
         "<code>feature_space.py</code>: <code>proxy_a_distance</code>.",
         "DANN did mix the domains (A-distance 1.83 → 0.69) and still classified worse: mixing domains is not enough.",
         ["feature space", "t-SNE", "proxy A-distance", "logistic regression"])
    d.figure("fig:tsne", "Features of dermoscopy (blue) and phone (orange) images for five models.",
             RESULT / "features" / "fig_tsne_domains.png")

    energy = f.energy["energy"]["ood"]
    step(d, "Refusing photos without a lesion",
         "First an energy-score threshold on the classifier; then a separate MobileNetV3-Small trained to say 'close-up "
         "of a skin lesion' or not, run before the classifier.",
         "A six-class model always answers one of six diseases, even for a hand or a flower, often with high confidence.",
         "<code>ood.py</code> (energy), <code>gate.py</code> and <code>colab_gate.ipynb</code> (gate), "
         "<code>mobile/lib/src/gate.dart</code> and <code>home_page.dart</code> (app).",
         f"Energy rejects only {1 - energy['imagenette']['accepted']:.0%} / {1 - energy['flowers']['accepted']:.0%} of "
         f"Imagenette / flowers. The gate accepts {gate['lesion_accepted']:.0%} of test lesion photos, rejects "
         f"{gate['healthy_skin_rejected']:.1%} of healthy skin and {1 - test['imagenette']['accepted']:.1%} / "
         f"{1 - test['flowers']['accepted']:.1%} of the unseen kinds.",
         ["out-of-distribution", "energy score", "softmax confidence", "binary classifier", "threshold",
          "false positive rate"])

    step(d, "Testing difficult pictures and measuring cost",
         "Eleven degradations (noise, blur, motion, contrast, exposure, shadow, colour cast, resolution, JPEG, clutter) "
         "at three levels; parameters, operations, time, memory and file size of both models.",
         "The course asks for challenging cases, and a phone app must be fast and small.",
         "<code>robustness.py</code>, <code>benchmark.py</code>; outputs in <code>result/robustness/</code> and "
         "<code>result/benchmark/</code>.",
         f"Clutter, noise, low contrast and darkness change the answer most. Classifier "
         f"{b['models']['classifier']['median_ms']:.0f} ms and gate {b['models']['gate']['median_ms']:.0f} ms on a "
         f"laptop CPU; APK {b['apk_mb']:.0f} MB.",
         ["robustness", "corruption", "latency", "memory", "multiply-adds", "parameters"])

    step(d, "Exporting the model",
         "The recipe 'augmentation + fine-tuning on all' retrained with all PAD patients and exported to ONNX with the "
         "preprocessing inside and the class activation maps as an extra output.",
         "The phone needs no PyTorch and no gradients, and it cannot normalise differently from training.",
         "<code>export.py</code>: <code>MobileModel</code> and <code>verify</code>, which compares ONNX Runtime with "
         "PyTorch before the file is accepted.",
         "Differences from PyTorch are tiny; the app model has no test set of its own, so its expected accuracy is the "
         f"cross-validated {full.ba:.3f} of its recipe.",
         ["ONNX", "export", "numerical verification", "deployment model", "class activation map"])

    step(d, "Building the Android app",
         "Pick or take a photo → same preprocessing → gate → classifier → six probabilities and a heatmap; self-check at "
         "start; no Internet permission.",
         "It shows the whole pipeline on a real device and keeps photos private.",
         "<code>mobile/lib/src/</code>: <code>preprocess.dart</code>, <code>classifier.dart</code>, <code>gate.dart</code>, "
         "<code>heatmap.dart</code>, <code>home_page.dart</code>; built with <code>mobile/build_apk.ps1</code>.",
         "Tested on an Android emulator; not yet tried on a physical phone.",
         ["Flutter", "Dart", "APK", "ONNX Runtime", "self-check", "privacy"])
    d.figure("fig:appflow", "The stages of one photo in the app.", report_method.app_diagram(), width="85%")

    step(d, "Testing, reproducing and writing up",
         "Unit tests and a smoke test of the whole pipeline on synthetic images; one command runs all stages and skips "
         "finished ones; Colab notebooks; the report, slides and this guide are built from the result files.",
         "Results that cannot be reproduced cannot be defended.",
         "<code>tests/</code>, <code>pipeline.py</code>, <code>protocol.py</code>, <code>colab_*.ipynb</code>, "
         "<code>ceng471/tools/</code>.", "",
         ["unit test", "smoke test", "reproducibility", "pipeline"])


def table_features() -> dict:
    """Accuracy of the domain classifier on the features of each model."""
    import pandas as pd
    return pd.read_csv(RESULT / "features" / "feature_distance.csv").set_index("model").domain_classifier_acc.to_dict()


def table_cam() -> dict:
    import pandas as pd
    cam = pd.read_csv(RESULT / "gradcam" / "cam_summary.csv").set_index(["domain", "model"])
    split = pd.read_csv(RESULT / "gradcam" / "cam_summary_by_correct.csv").set_index(["domain", "model", "correct"])
    return {"isic": cam.loc[("isic", "baseline")].border_ratio, "pad": cam.loc[("pad", "baseline")].border_ratio,
            "right": split.loc[("pad", "baseline", True)].border_ratio,
            "wrong": split.loc[("pad", "baseline", False)].border_ratio}


# ------------------------------------------------------------------------------------------ part 4
def examples(d: Doc, f):
    """Small calculations an examiner may ask for, computed here so that they are exact."""
    d.heading(1, "Worked examples (level 4)")
    d.p("Do each of these once by hand. They are the calculations behind the numbers in the project.")

    d.heading(2, "Confusion matrix, accuracy and balanced accuracy")
    cm = np.array([[80, 15, 5], [10, 8, 2], [3, 1, 6]])
    recall = cm.diagonal() / cm.sum(1)
    precision = cm.diagonal() / cm.sum(0)
    f1 = 2 * precision * recall / (precision + recall)
    d.table("tab:cm", "A toy test set with three classes (rows: truth, columns: answer).",
            ["", "says A", "says B", "says C", "recall", "precision", "F1"],
            [[f"true {n}"] + [str(v) for v in cm[i]] + [f"{recall[i]:.2f}", f"{precision[i]:.2f}", f"{f1[i]:.2f}"]
             for i, n in enumerate("ABC")])
    d.p(f"Accuracy = (80 + 8 + 6) / {cm.sum()} = {cm.diagonal().sum() / cm.sum():.3f}. Balanced accuracy = mean recall "
        f"= ({recall[0]:.2f} + {recall[1]:.2f} + {recall[2]:.2f}) / 3 = {recall.mean():.3f}. Macro-F1 = "
        f"{f1.mean():.3f}. The accuracy looks better because the large class A is easy. A program that answers 'A' "
        f"every time would get accuracy {cm.sum(1)[0] / cm.sum():.3f} but balanced accuracy {1 / 3:.3f}.")

    d.heading(2, "Softmax, loss and energy")
    z = np.array([2.0, 1.0, 0.1])
    p = np.exp(z) / np.exp(z).sum()
    energy = math.log(np.exp(z).sum())
    tau = f.energy["energy"]["threshold"]
    d.p(f"Logits z = (2.0, 1.0, 0.1). Softmax: p = e<sup>z</sup> / Σe<sup>z</sup> = ({p[0]:.3f}, {p[1]:.3f}, "
        f"{p[2]:.3f}). If the truth is the second class, the cross-entropy is −ln {p[1]:.3f} = {-math.log(p[1]):.2f}; "
        f"if it is the first, only {-math.log(p[0]):.2f}. The energy score is ln Σe<sup>z</sup> = {energy:.2f}; with the "
        f"threshold {tau:.2f} of our classifier this input would be accepted. Adding the same number to all logits leaves "
        "the softmax unchanged but changes the energy: the energy keeps information that the softmax throws away.")

    d.heading(2, "Class weights")
    counts = {c: v[0] for c, v in f.data["isic"]["counts"].items()}
    n, k = sum(counts.values()), len(counts)
    weight = {c: math.sqrt(n / (k * v)) for c, v in counts.items()}
    d.p(f"w<sub>c</sub> = √(N / (K·n<sub>c</sub>)) with N = {n:,} training images and K = {k}. NV has "
        f"{counts['NV']:,} images: w = {weight['NV']:.2f}. SCC has {counts['SCC']:,}: w = {weight['SCC']:.2f}. An SCC "
        f"mistake therefore counts {weight['SCC'] / weight['NV']:.1f} times as much as a nevus mistake; without the "
        f"square root it would count {counts['NV'] / counts['SCC']:.0f} times as much.")

    d.heading(2, "The bicubic weights")
    a = -0.5

    def keys(t):
        t = abs(t)
        if t <= 1:
            return (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1
        return a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a if t < 2 else 0.0

    weights = [keys(t) for t in (-1.5, -0.5, 0.5, 1.5)]
    d.p("When enlarging, a new pixel exactly halfway between two old ones uses the four nearest at distances 1.5, 0.5, "
        f"0.5 and 1.5. With the Keys kernel (a = −0.5) their weights are {', '.join(f'{w:.4f}' for w in weights)}; they "
        f"sum to {sum(weights):.0f}. The negative outer weights sharpen edges. When shrinking by 4, the kernel is "
        "stretched four times, so about 16 input pixels contribute to each output pixel in each direction: that is the "
        "anti-aliasing.")

    d.heading(2, "The DANN strength λ")
    lam = lambda q: 0.3 * (2 / (1 + math.exp(-10 * q)) - 1)  # noqa: E731
    d.p(f"λ(p) = 0.3 · (2 / (1 + e<sup>−10p</sup>) − 1). At the start p = 0: λ = {lam(0):.0f}. After 10% of training: "
        f"{lam(0.1):.3f}; halfway: {lam(0.5):.3f}; at the end: {lam(1):.3f}. The discriminator is untrained at first, so "
        "its gradient is noise and is almost switched off.")

    d.heading(2, "Proxy A-distance and gap recovered")
    gap = f.gap.loc["Balanced accuracy"]
    full = f.methods.loc["ft_smartphone_aug_kall"]
    acc = table_features()
    error = {k: 1 - acc[k] for k in ("baseline", "dann")}
    d.p("d<sub>A</sub> = 2(1 − 2ε), where ε is the error of a classifier that guesses the domain. For the baseline "
        f"ε = {error['baseline']:.4f}, so d<sub>A</sub> = {2 * (1 - 2 * error['baseline']):.2f}; for DANN ε = "
        f"{error['dann']:.4f}, so d<sub>A</sub> = {2 * (1 - 2 * error['dann']):.2f}. Random guessing (ε = 0.5) would "
        "give 0.")
    d.p(f"Gap recovered = (BA<sub>method</sub> − BA<sub>base, phone</sub>) / (BA<sub>base, dermoscopy</sub> − "
        f"BA<sub>base, phone</sub>) = ({full.ba:.3f} − {gap.cross_domain:.3f}) / ({gap.in_domain:.3f} − "
        f"{gap.cross_domain:.3f}) = {full.gap_recovered_pct:.0f}%. It compares numbers from two different test sets, so "
        "100% does not mean that the phone problem is solved.")

    d.heading(2, "One bootstrap resample")
    d.p("Suppose the test set has patients P1, P2, P3. One resample draws three patients <i>with replacement</i>, for "
        "example P2, P2, P3. All photos of P2 are counted twice and those of P1 not at all; the metric is computed on "
        "this set. After 1,000 resamples, the 25th smallest and 25th largest values bound the 95% interval.")


# ------------------------------------------------------------------------------------------ part 5
def expert(d: Doc, f):
    m = f.methods
    d.heading(1, "Expert corner: limits, criticism and alternatives (level 4)", flow=True)
    d.heading(2, "What the numbers do and do not show")
    d.ul(["The dermoscopy and phone test sets differ in appearance <i>and</i> in class mix, population and how diagnoses "
          "were confirmed. The gap mixes all of these.",
          "Intervals describe the sampling of patients and the three seeds, not other hospitals, phones or skin tones.",
          "Many methods were compared without a correction for multiple comparisons; small differences (0.01–0.02) are "
          "not evidence.",
          f"A balanced accuracy of {m.loc['ft_smartphone_aug_kall'].ba:.2f} on six classes is far from clinical use: "
          "squamous cell carcinoma is found in only about one case in five by the app's recipe.",
          "The degradation study uses 24 small crops and measures only whether the answer changes."])
    d.heading(2, "Questions that attack the weak points")
    d.table("tab:weak", "Honest answers to critical questions.", ["Criticism", "Answer"], [
        ["Augmentation strengths were chosen by eye.",
         "True. Tuning them on phone data would use target information; a proper study would tune them on a separate "
         "phone validation set."],
        ["Fine-tuning ruins dermoscopy accuracy.",
         "Training continues on phone images only (forgetting). Mixing in ISIC images or first training only the last "
         "layer (linear probing) are the usual remedies; not tried."],
        ["DANN is a weak, old method.",
         "It is the classic reference. With different class mixes, class-conditional alignment (CDAN) or label-shift "
         "correction would be the next thing to try; not implemented."],
        ["The gate numbers are too good.",
         "Most negatives come from the same collections as its training data, so they are optimistic; the two unseen "
         "kinds give a better idea, and arbitrary phone photos have not been collected."],
        ["The app was not tried on a phone.",
         "It was tested on an emulator, and the parity check shows the same outputs as Python. Speed and camera "
         "behaviour on real phones still need testing."],
        ["Why not segment the lesion first?",
         "Neither dataset has lesion masks to train or check a segmentation; a wrong crop would add errors. It is a "
         "possible extension."],
    ], num_from=99, widths=["32%", "68%"], keep=False)
    d.heading(2, "How you would continue")
    d.ul(["Collect a fresh set of phone photos (lesions and healthy skin, several phones and skin tones) as a true test.",
          "Calibrate the probabilities (for example temperature scaling) and report calibration error.",
          "Try test-time augmentation, class-prior correction and conditional adversarial alignment.",
          "Crop around the lesion with a learned mask to remove background, and add age and body site as inputs."])
    keywords(d, "linear probing", "CDAN", "label-shift correction", "calibration", "temperature scaling",
             "test-time augmentation", "external validation")


# ------------------------------------------------------------------------------------------ part 6
def people(d: Doc, f, t: dict, numbers: dict):
    names = [todo(x["name"]) for x in t["members"]]
    d.heading(1, "Who did what")
    d.p(f"The agreed split: <b>Person 1</b> ({names[0]}) covers data preparation, label harmonisation, patient-level "
        f"splits, the baseline and the evaluation with in-domain results; <b>Person 2</b> ({names[1]}) covers the "
        "smartphone augmentation, fine-tuning, DANN, cross-domain results and Grad-CAM. Work beyond this list is marked "
        "<i>additional</i> and was divided between both.")
    d.note("Check this list before submitting: the instructor may question each of you about your own items. If the real "
           "division was different, edit ceng471/tools/contributions.py and rebuild the report and this guide.")
    for i, items in enumerate((PERSON_1, PERSON_2), 1):
        d.heading(2, f"Person {i}: what you did, and the parts of the project it belongs to")
        for title, text, files, extra in items:
            sections, slides = WHERE[title]
            refs = ", ".join(f"§{numbers[s]}" for s in sections)
            d.raw(f"<p><b>• {title}</b>{' <i>(additional)</i>' if extra else ''}<br>{text}<br>"
                  f"<span class='small'>Files: <code>{files}</code> · Report: {refs} · Slides: {slides}</span></p>")

    d.heading(2, "Map of the repository")
    d.table("tab:map", "Which person is responsible for which part.", ["Part of the project", "Person 1", "Person 2"], [
        ["labels.py, prepare.py (data, splits, cache)", "●", ""],
        ["models.py, engine.py, train.py", "classifier, baseline", "fine-tuning, DANN"],
        ["data.py", "class weights, loading", "target subsets"],
        ["augment.py, scripts/visualize_aug.py", "", "●"],
        ["metrics.py, evaluate.py", "●", ""],
        ["report.py (package), result/report/", "in-domain results", "cross-domain results"],
        ["pipeline.py, protocol.py, colab_pipeline.ipynb, tests/", "●", ""],
        ["gradcam.py, feature_space.py", "", "●"],
        ["export.py", "", "●"],
        ["gate.py, colab_gate.ipynb", "●", ""],
        ["ood.py, mobile/lib/src/ood.dart", "", "●"],
        ["robustness.py, benchmark.py, colab_robustness.ipynb", "●", ""],
        ["mobile/lib/src/preprocess.dart", "●", ""],
        ["mobile/lib/ (app screens, classifier, gate, heatmap)", "", "●"],
        ["mobile/build_apk.ps1, integration_test/, release/, USER_GUIDE.md", "", "●"],
        ["scripts/predict_photo.py (demo), ceng471/ documents", "data, preprocessing, evaluation, gate",
         "adaptation, results, application"],
    ], num_from=99, widths=["52%", "24%", "24%"], keep=False)
    d.heading(2, "The seven kinds of contribution in the course guidelines")
    d.table("tab:categories", "Contributions by category.", ["Category", "Person 1", "Person 2"],
            [list(c) for c in CATEGORIES], num_from=99, widths=["18%", "41%", "41%"], keep=False)
    d.heading(2, "Learn your partner's part")
    d.p("A student who cannot answer fundamental questions about <i>any</i> part gets a project grade of zero. Before "
        "the presentation, explain these to each other without notes:")
    d.table("tab:swap", "What each person must learn from the other.", ["Person 1 learns from Person 2", "Person 2 learns "
                                                                     "from Person 1"], [
        ["Why and how the augmentation removes the dermoscope ring", "Why splits are by patient and lesion"],
        ["How fine-tuning is tested without leakage, and its price", "Balanced accuracy and the cluster bootstrap"],
        ["Gradient reversal and why DANN failed here", "Aliasing and the anti-aliased resize, also on the phone"],
        ["What Grad-CAM computes and what it cannot show", "How the gate is trained and its threshold chosen"],
        ["The app flow, the ONNX export and the self-check", "The degradation study and the cost measurements"],
    ], num_from=99, widths=["50%", "50%"])


# ------------------------------------------------------------------------------------------ parts 7, 8
def questions(d: Doc, items_by_topic: list):
    d.heading(1, "Likely questions and answers", flow=True)
    d.p("Say the answers in your own words; the examiner will ask follow-up questions.")
    for topic, items in items_by_topic:
        d.heading(2, topic)
        for question, answer in items:
            d.raw(f"<p><b>Q: {question}</b><br>{answer}</p>")


def glossary(d: Doc):
    d.heading(1, "Glossary of keywords")
    d.table("tab:glossary", "All keywords, alphabetically.", ["Keyword", "Meaning"],
            [[f"<b>{k}</b>", v] for k, v in sorted(GLOSSARY.items(), key=lambda kv: kv[0].lower())],
            num_from=99, widths=["28%", "72%"], keep=False)


def front(t: dict, toc: str) -> str:
    cover = f"""<section class="cover">
<div class="course">{t['course']} · {t['semester']} Semester</div>
<div class="kind">Study guide</div>
<div class="title">{TITLE}</div>
<div class="sub">What was done and why, the keywords, worked examples, who did what and likely questions</div>
<div class="foot">Companion to the project report and slides · Group {todo(t['group'])}<br>{t['date']}</div>
</section>"""
    how = """<h1 class="flow" style="margin-top:0">How to use this guide</h1>
<p>Read it in order the first time. <b>Level 1</b> tells the story without technical words. <b>Level 2</b> explains
every concept from zero. <b>Level 3</b> walks through the project step by step: what, why, where in the code, what came
out. <b>Level 4</b> adds calculations by hand, criticism and alternatives. Then come the division of work, likely exam
questions and a glossary.</p>
<p>A good plan before the presentation: day 1, parts 1–2; day 2, part 3 with the code open; day 3, the worked examples
and the questions; day 4, rehearse the talk and the demo (ceng471/presentation/DEMO.md).</p>"""
    return f"{STYLE}{cover}{how}<h1>Contents</h1>{toc}"


def main():
    f, t, d = facts(), team(), Doc()
    numbers = report_section_numbers(f, t)
    story(d, f)
    foundations(d, f)
    walkthrough(d, f)
    examples(d, f)
    expert(d, f)
    people(d, f, t, numbers)
    qa = build_questions(f)
    questions(d, qa)
    glossary(d)
    pages = build_pdf(d, lambda toc: front(t, toc), OUT, TITLE)
    print(f"{OUT} written: {pages} pages; {sum(len(q) for _, q in qa)} questions, {len(GLOSSARY)} keywords")


if __name__ == "__main__":
    main()
