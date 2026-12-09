"""Methodology, datasets and implementation sections of the course report (used by report.py)."""
from __future__ import annotations

from common import FIGURES, RESULT, Doc, arrow, box, example_panel, svg


# ------------------------------------------------------------------------------------------- MathML
def row(*x):
    return "<mrow>" + "".join(x) + "</mrow>"


def mi(x):
    return f"<mi>{x}</mi>"


def mo(x):
    return f"<mo>{x}</mo>"


def mn(x):
    return f"<mn>{x}</mn>"


def mt(x):
    return f"<mtext>{x}</mtext>"


def sub(a, b):
    return f"<msub>{a}{b}</msub>"


def sup(a, b):
    return f"<msup>{a}{b}</msup>"


def subsup(a, b, c):
    return f"<msubsup>{a}{b}{c}</msubsup>"


def frac(a, b):
    return f"<mfrac>{a}{b}</mfrac>"


def sqrt(*x):
    return "<msqrt>" + "".join(x) + "</msqrt>"


def total(low, high=None):
    return f"<munderover><mo>∑</mo>{low}{high}</munderover>" if high else f"<munder><mo>∑</mo>{low}</munder>"


def par(*x):
    return row(mo("("), *x, mo(")"))


def absv(x):
    return row(mo("|"), x, mo("|"))


def cases(rows):
    body = "".join(f"<mtr><mtd style='text-align:left'>{a}</mtd><mtd style='text-align:left'>{b}</mtd></mtr>"
                   for a, b in rows)
    return row(mo("{"), f"<mtable columnalign='left left'>{body}</mtable>")


GAP = "<mspace width='1.2em'/>"


# ------------------------------------------------------------------------------------------- diagrams
def pipeline_diagram() -> str:
    data, work, out = ("#eef4fc", "#2a78d6"), ("#f3eefc", "#6d4bc4"), ("#eef8f2", "#1f8a5b")
    p = [box(5, 8, 160, 46, "ISIC 2019, dermoscopy\n24,839 images", *data),
         box(5, 66, 160, 46, "PAD-UFES-20, phones\n2,298 images", *data),
         box(200, 37, 135, 46, "Label harmonisation\n6 shared classes", *data),
         box(370, 37, 165, 46, "EXIF, centre square,\nbicubic 256×256 cache", *data),
         box(570, 37, 140, 46, "Grouped splits\nlesion / patient", *data),
         box(530, 140, 180, 46, "GPU augmentation\nstandard or smartphone", *work),
         box(335, 140, 160, 46, "EfficientNet-B0\n(ImageNet start)", *work),
         box(110, 140, 190, 46, "Training: baseline,\naugmentation, fine-tune, DANN", *work),
         box(5, 235, 160, 46, "Metrics with cluster\nbootstrap intervals", *out),
         box(180, 235, 150, 46, "Grad-CAM and\nfeature distance", *out),
         box(360, 235, 150, 46, "ONNX export\n+ parity check", *out),
         box(540, 235, 170, 46, "Android app:\ngate → classifier → heatmap", *out),
         box(540, 305, 170, 46, "Lesion gate training\nMobileNetV3-Small", *work),
         arrow([(165, 31), (182, 31), (182, 52), (200, 52)]), arrow([(165, 89), (182, 89), (182, 68), (200, 68)]),
         arrow([(335, 60), (370, 60)]), arrow([(535, 60), (570, 60)]), arrow([(640, 83), (640, 140)]),
         arrow([(530, 163), (495, 163)]), arrow([(335, 163), (300, 163)]),
         arrow([(150, 186), (150, 210), (85, 210), (85, 235)]), arrow([(205, 186), (205, 235)]),
         arrow([(260, 186), (260, 210), (435, 210), (435, 235)]), arrow([(510, 258), (540, 258)]),
         arrow([(625, 305), (625, 281)])]
    return svg(715, 355, p)


def app_diagram() -> str:
    step, stop = ("#eef4fc", "#2a78d6"), ("#fdecea", "#c4432b")
    p = [box(60, 5, 360, 44, "Photo from camera or gallery\n(the system reduces it to at most 2048 px)", *step),
         box(60, 70, 360, 44, "Decode, apply EXIF orientation, convert to RGB", *step),
         box(60, 135, 360, 44, "Centre square, Pillow-style bicubic resize\n→ 256×256×3 bytes", *step),
         box(60, 200, 360, 48, "Lesion gate (MobileNetV3-Small, ONNX)\nprobability of a skin lesion ≥ 0.5 ?", *step),
         box(495, 202, 205, 44, "No: “No skin lesion found”\nthe photo is not classified", *stop),
         box(60, 280, 360, 60, "Classifier (ONNX): ÷255, bilinear 224, normalise,\nEfficientNet-B0 → 6 probabilities,"
                               "\n6 class activation maps 7×7, logits", *step),
         box(60, 372, 360, 44, "Map of the top class → upsample to 256×256,\nyellow-to-red where it exceeds 0.2", *step),
         box(60, 440, 360, 44, "Screen: probabilities, heatmap, warnings", "#eef8f2", "#1f8a5b"),
         arrow([(240, 49), (240, 70)]), arrow([(240, 114), (240, 135)]), arrow([(240, 179), (240, 200)]),
         arrow([(420, 224), (495, 224)], "no", 457, 217), arrow([(240, 248), (240, 280)], "yes", 262, 268),
         arrow([(240, 340), (240, 372)]), arrow([(240, 416), (240, 440)])]
    return svg(705, 490, p)


def dann_diagram() -> str:
    source, target, net, rev = ("#eef4fc", "#2a78d6"), ("#fdf3ea", "#d9731c"), ("#f3eefc", "#6d4bc4"), ("#fdecea", "#c4432b")
    p = [box(5, 40, 150, 46, "Source images\nISIC, with labels", *source),
         box(5, 120, 150, 46, "Target images\nPAD, without labels", *target),
         box(190, 80, 150, 46, "Feature extractor G_f\nEfficientNet-B0", *net),
         box(375, 20, 150, 46, "Label classifier G_y\n(six classes)", *net),
         box(560, 20, 145, 46, "Class loss L_y\nsource only", "#eef8f2", "#1f8a5b"),
         box(375, 135, 150, 56, "Gradient reversal\nforward: identity\nbackward: × (−λ)", *rev),
         box(560, 140, 145, 46, "Discriminator G_d\n512–512–1", *net),
         box(560, 215, 145, 38, "Domain loss L_d", "#eef8f2", "#1f8a5b"),
         arrow([(155, 63), (172, 63), (172, 95), (190, 95)]), arrow([(155, 143), (172, 143), (172, 111), (190, 111)]),
         arrow([(340, 103), (357, 103), (357, 43), (375, 43)], "f", 349, 70), arrow([(525, 43), (560, 43)]),
         arrow([(340, 103), (357, 103), (357, 163), (375, 163)], "f", 349, 140), arrow([(525, 163), (560, 163)]),
         arrow([(632, 186), (632, 215)])]
    return svg(710, 258, p)


# ------------------------------------------------------------------------------------------- methodology
def methodology(d: Doc, f):
    d.heading(1, "Methodology", label="sec:method")
    d.heading(2, "Overview")
    d.p(f"{d.ref('fig:pipeline')} shows the whole system. The image-processing steps (decoding, cropping, resampling, "
        "augmentation, degradations and heatmaps) are implemented in the project; the convolutional networks are "
        "standard architectures with ImageNet weights, trained further here.")
    d.figure("fig:pipeline", "Block diagram of the study (training and evaluation) and of the application.",
             pipeline_diagram())

    d.heading(2, "Image representation and preprocessing", label="sec:preprocessing")
    d.p("A colour image is an array of H×W×3 bytes (8 bits per channel, values 0–255, RGB order). Every picture is "
        "prepared the same way for training, testing and on the phone:")
    d.ul(["<b>Decoding and orientation.</b> The file is decoded and the EXIF orientation tag is applied, so a phone "
          "photo taken sideways is turned upright. The result is converted to RGB.",
          "<b>Centre square.</b> With side s = min(H, W), the square starting at ((W−s)/2, (H−s)/2) is taken (as "
          "PIL.ImageOps.fit does; the offsets may be half pixels).",
          "<b>Anti-aliased bicubic resize to 256×256.</b> Described below.",
          "<b>Network input.</b> Values are divided by 255, resized bilinearly to 224×224 and normalised per channel with "
          "the ImageNet statistics. On the phone this last step is inside the exported model."], ordered=True)
    d.p(f"<b>Resampling.</b> Shrinking a photo of several thousand pixels to 256 pixels without a low-pass filter makes "
        f"fine texture alias into false patterns {d.cite('gonzalez')}. Pillow's bicubic resize avoids this by using the "
        f"cubic convolution kernel of Keys {d.cite('keys')} with a = −0.5 and widening it by the reduction factor:")
    t = mi("t")
    d.equation(row(mi("W"), par(t), mo("="), cases([
        (row(par(mi("a"), mo("+"), mn(2)), sup(absv(t), mn(3)), mo("−"), par(mi("a"), mo("+"), mn(3)),
             sup(absv(t), mn(2)), mo("+"), mn(1)), row(mt("if&#160;"), absv(t), mo("≤"), mn(1))),
        (row(mi("a"), sup(absv(t), mn(3)), mo("−"), mn(5), mi("a"), sup(absv(t), mn(2)), mo("+"), mn(8), mi("a"),
             absv(t), mo("−"), mn(4), mi("a")), row(mt("if&#160;"), mn(1), mo("<"), absv(t), mo("<"), mn(2))),
        (mn(0), mt("otherwise"))])), "eq:keys")
    d.equation(row(sub(mi("O"), mi("i")), mo("="), total(mi("k")), sub(mi("w"), row(mi("i"), mi("k"))),
                   sub(mi("I"), mi("k")), GAP, sub(mi("w"), row(mi("i"), mi("k"))), mo("="),
                   frac(row(mi("W"), par(frac(row(mi("k"), mo("+"), mn("0.5"), mo("−"), sub(mi("c"), mi("i"))),
                                               sub(mi("s"), mi("f"))))),
                        row(total(mi("j")), mi("W"), par(frac(row(mi("j"), mo("+"), mn("0.5"), mo("−"),
                                                                  sub(mi("c"), mi("i"))), sub(mi("s"), mi("f"))))))),
               "eq:resample")
    d.p("Here I is a row (or column) of input pixels, O the output, s = box length / 256 the reduction factor, "
        "c<sub>i</sub> = box start + (i + 0.5)·s the position of output pixel i in input coordinates and "
        "s<sub>f</sub> = max(s, 1) the widening of the kernel. At the image border the window is cut and the remaining "
        "weights are normalised to sum to one. The filter is separable, so it runs as a horizontal and then a vertical "
        f"pass; Pillow stores the weights as 22-bit fixed-point integers. {d.ref('fig:kernel')} shows the kernel, and "
        f"{d.ref('sec:resampling-results')} measures the effect.")
    d.figure("fig:kernel", "Keys cubic kernel when enlarging (left) and widened by a factor of 4 when shrinking "
                           "(right); the dots are the weights of the input pixels for one output pixel.",
             FIGURES / "fig_kernel.png", width="88%")
    d.p("The training cache is built once with this resize (for JPEG files Pillow's draft mode first decodes at a "
        "reduced size, which is faster). The application repeats the resize with a Dart port of Pillow's code that gives "
        "byte-identical results on the PNG test images and differs by at most 3 grey levels on the JPEG test image with "
        "EXIF rotation (decoder differences). For very large camera photos the phone first lets the system reduce the "
        "photo to at most 2048 px, so end-to-end pixels can differ slightly from a Pillow resize of the original.")

    d.heading(2, "Classifier and source training")
    d.p(f"The classifier is torchvision's EfficientNet-B0 {d.cite('efficientnet')} in PyTorch {d.cite('pytorch')}, "
        f"started from ImageNet weights {d.cite('imagenet')}. Its last convolutional feature map A has 1280 channels of "
        "7×7 values for a 224×224 input. Global average pooling gives a 1280-element feature vector, followed by dropout "
        "(0.2) and a linear layer with six outputs, the <b>logits</b> z. The softmax turns them into probabilities:")
    d.equation(row(sub(mi("p"), mi("k")), mo("="), frac(sup(mi("e"), sub(mi("z"), mi("k"))),
                                                        row(total(row(mi("j"), mo("="), mn(1)), mn(6)),
                                                            sup(mi("e"), sub(mi("z"), mi("j")))))), "eq:softmax")
    d.p("Training minimises the cross-entropy weighted by class, so that rare diagnoses are not ignored. With N training "
        "images, K = 6 classes and n<sub>c</sub> images of class c, the weight is the square root of the inverse "
        "frequency:")
    d.equation(row(mi("L"), mo("="), mo("−"),
                   frac(row(total(mi("i")), sub(mi("w"), sub(mi("y"), mi("i"))), mi("ln"), mo("⁡"),
                            sub(mi("p"), row(mi("i"), mo(","), sub(mi("y"), mi("i"))))),
                        row(total(mi("i")), sub(mi("w"), sub(mi("y"), mi("i"))))), GAP,
                   sub(mi("w"), mi("c")), mo("="), sqrt(frac(mi("N"), row(mi("K"), sub(mi("n"), mi("c")))))), "eq:loss")
    counts = f.data["isic"]["counts"]
    n_train = sum(v[0] for v in counts.values())
    d.table("tab:weights", "Class weights of the ISIC training split (square root of N / (6·n<sub>c</sub>)).",
            ["Class"] + list(counts), [["Training images"] + [f"{v[0]:,}" for v in counts.values()],
                                       ["Weight"] + [f"{(n_train / (6 * v[0])) ** 0.5:.2f}" for v in counts.values()]])
    d.p(f"The optimiser is AdamW {d.cite('adamw')} (learning rate 3·10<sup>−4</sup>, weight decay 10<sup>−4</sup>) with "
        f"one warm-up epoch followed by cosine decay {d.cite('sgdr')}, 15 epochs, batch size 64, mixed precision "
        f"{d.cite('amp')} and gradient-norm clipping at 5. With step t, warm-up length t<sub>w</sub> and total steps T:")
    d.equation(row(mi("η"), par(mi("t")), mo("="), sub(mi("η"), mn(0)), mo("·"), cases([
        (frac(row(mi("t"), mo("+"), mn(1)), sub(mi("t"), mi("w"))), row(mt("if&#160;"), mi("t"), mo("<"), sub(mi("t"), mi("w")))),
        (row(frac(mn(1), mn(2)), par(mn(1), mo("+"), mi("cos"), mo("⁡"),
                                     frac(row(mi("π"), par(mi("t"), mo("−"), sub(mi("t"), mi("w")))),
                                          row(mi("T"), mo("−"), sub(mi("t"), mi("w")))))), mt("otherwise"))])), "eq:lr")
    d.p("The checkpoint with the best <b>ISIC validation</b> balanced accuracy is kept. PAD-UFES-20 is only plotted "
        "after each epoch and never used to choose the model.")

    d.heading(2, "Smartphone-style augmentation", label="sec:augmentation")
    d.p("Augmentation changes each training image randomly, so that the network learns what stays the same. The "
        "<b>standard</b> augmentation (baseline) applies a random affine transform (any rotation, horizontal flip, "
        "scale 0.8–1.05, shift up to ±0.12 of half the side; empty corners stay black, like a dermoscope vignette) and "
        "mild brightness, contrast and saturation changes (×0.85–1.15). The <b>smartphone-style</b> augmentation applies "
        f"the chain of {d.ref('lst:aug')} to 70% of the samples and the standard one to the rest. All operations are "
        "vectorised on the GPU and written from basic image-processing operations.")
    d.listing("lst:aug", "Smartphone-style augmentation of one training image (domainshift/augment.py); p is the "
                         "probability that a step is applied.", """
input: x, a 256×256 RGB image with values in [0, 1]
1  M  ← dermoscope_surround(x)                    # near-black region connected to the border
2  x  ← fill(x, M, local skin colour + texture), soft edge
3  A  ← random affine: rotation, flip, scale 1.0–1.7 (zoom out) or 0.75–1.0 (zoom in), shift
4  x  ← warp(x, A) to 224×224; pixels outside the source become textured skin colour
5  x  ← colour gains R,B ±18%, G ±6% (p=0.8); gamma 0.7–1.4 (p=0.5)
6  x  ← brightness 0.7–1.25, contrast 0.75–1.25, saturation 0.65–1.3 (p=0.8)
7  x  ← x · (1 + α (u cos φ + v sin φ)), α 0.1–0.5            # uneven light (p=0.5)
8  x  ← x + g · exp(−|(u,v) − c|² / 2σ²)                       # glare spot (p=0.2)
9  x  ← Gaussian blur σ 0.4–2 px (p=0.35); motion blur 3–9 px (p=0.1)
10 x  ← shrink to 30–75% and enlarge again (p=0.3)
11 x  ← x + σ_r ε₁ + σ_s √x ε₂                                  # sensor noise (p=0.5)
12 x  ← JPEG model with quality 25–90 (p=0.35)
output: x clipped to [0, 1]          (u, v: pixel coordinates in [−1, 1])
""")
    d.p("<b>Removing the dermoscope surround (steps 1–2).</b> A pixel is near-black if its largest channel is below 0.12. "
        "An image counts as dermoscopic if at least three of its four corner squares are mostly near-black. For such "
        f"images the surround is found by <b>morphological reconstruction</b> {d.cite('gonzalez')}: starting from the "
        "near-black border pixels, a 3×3 dilation is repeated and intersected with the near-black mask, on a 64×64 grid "
        "for speed, until the region connected to the border is complete:")
    d.equation(row(sub(mi("R"), row(mi("n"), mo("+"), mn(1))), mo("="), par(sub(mi("R"), mi("n")), mo("⊕"), mi("B")),
                   mo("∩"), mi("D"), GAP, sub(mi("R"), mn(0)), mo("="), mi("D"), mo("∩"), mt("border")), "eq:recon")
    d.p("Here D is the near-black mask and B a 3×3 structuring element. Connectivity to the border and a minimum radius "
        "(nothing closer than 0.45 to the centre can be painted) protect dark lesions in the middle. A dim soft rim is "
        "added a few pixels deep. The region is filled with the skin colour measured just inside it, low-frequency "
        "random texture and fine noise, and blended through a Gaussian-blurred mask.")
    d.p("<b>Geometry (steps 3–4).</b> Each output pixel (u, v) samples the input at (u′, v′) by bilinear interpolation, "
        "with rotation R(θ), flip F, scale s and shift τ. A scale above 1 zooms out: the lesion becomes smaller and more "
        "skin appears around it.")
    d.equation(row(par(f"<mtable><mtr><mtd>{mi('u′')}</mtd></mtr><mtr><mtd>{mi('v′')}</mtd></mtr></mtable>"), mo("="),
                   mi("s"), mo("·"), mi("R"), par(mi("θ")), mi("F"),
                   par(f"<mtable><mtr><mtd>{mi('u')}</mtd></mtr><mtr><mtd>{mi('v')}</mtd></mtr></mtable>"), mo("+"),
                   mi("τ")), "eq:affine")
    d.p("<b>Photometry and optics (steps 5–10).</b> Colour gains imitate a wrong white balance, gamma and brightness a "
        "different exposure, the planar ramp a side light and the Gaussian spot a specular reflection. Blur is a "
        "separable Gaussian or a line-shaped kernel with reflection at the borders; shrinking and enlarging removes "
        "detail like a low-resolution camera.")
    d.p("<b>Noise and compression (steps 11–12).</b> The noise model adds a constant read noise σ<sub>r</sub> and a "
        "signal-dependent shot noise σ<sub>s</sub>√x, with ε<sub>1</sub>, ε<sub>2</sub> standard normal. JPEG artefacts "
        f"are reproduced with the steps of the standard {d.cite('jpeg')}: conversion to YCbCr, 4:2:0 chroma subsampling, "
        "the discrete cosine transform D of 8×8 blocks B, and rounding of the coefficients with the quantisation table T "
        "scaled by the quality q:")
    d.equation(row(mi("F"), mo("="), mi("D"), mi("B"), sup(mi("D"), mi("T")), GAP,
                   sub(mi("F"), mi("q")), mo("="), mi("round"), mo("⁡"), par(frac(mi("F"), mi("Q"))), mo("⊙"), mi("Q"),
                   GAP, mi("Q"), mo("="), mi("⌊"), frac(row(mi("T"), mo("·"), mi("S")), mn(100)), mo("+"), mn("0.5"),
                   mi("⌋"), GAP, mi("S"), mo("="), cases([(frac(mn(5000), mi("q")), row(mi("q"), mo("<"), mn(50))),
                                                           (row(mn(200), mo("−"), mn(2), mi("q")),
                                                            row(mi("q"), mo("≥"), mn(50)))])), "eq:jpeg")
    d.p(f"{d.ref('fig:augstages')} shows the stages on two dermoscopic images and {d.ref('fig:augpreview')} compares the "
        "results with real smartphone photos. The imitation is visibly imperfect: the filled skin can look blotchy and "
        "a faint circle of a soft field of view can remain.")
    d.figure("fig:augstages", "Stages of the smartphone augmentation: input, near-black pixels (white), surround found "
                              "by reconstruction, filled surround, wider framing, camera effects.",
             FIGURES / "fig_augmentation_stages.png")
    d.figure("fig:augpreview", "ISIC images (first row), standard augmentation (second), two draws of the smartphone "
                               "augmentation and real PAD-UFES-20 photos (last row).",
             RESULT / "report" / "aug_preview.png", width="92%")

    d.heading(2, "Fine-tuning on the target domain")
    d.p("Fine-tuning continues training a source model on a few <b>labelled</b> smartphone images, so that it adapts to "
        "the target. It starts from the baseline or from the augmentation model, trains all layers and uses the labelled "
        "images of four patient folds: k = 5, 10, 20 or 50 per class (all of a class if it has fewer), or every image "
        "('all', about 1,840). Settings: AdamW, learning rate 5·10<sup>−5</sup>, 10 epochs, at least 10 updates per "
        "epoch (100 updates for k ≤ 50, 290–300 for 'all'), standard augmentation with mirrored borders, class weights "
        "from the subset. The last model is evaluated on the fifth fold: no target labels are used to choose it.")

    d.heading(2, "Domain-adversarial training (DANN)")
    d.p(f"DANN {d.cite('grl', 'dann')} adapts <b>without target labels</b>: besides classifying source images, a small "
        "discriminator tries to tell source features from target features, and a gradient-reversal layer makes the "
        f"feature extractor work against it ({d.ref('fig:dann')}). Forward, the layer passes the features unchanged; "
        "backward, it multiplies the gradient by −λ. The parameters therefore play a minimax game:")
    d.figure("fig:dann", "Domain-adversarial training with a gradient-reversal layer.", dann_diagram())
    d.equation(row(subsup(mi("min"), row(sub(mi("θ"), mi("f")), mo(","), sub(mi("θ"), mi("y"))), mo("")),
                   mo("⁡"), sub(mi("L"), mi("y")), mo("−"), mi("λ"), sub(mi("L"), mi("d")), GAP,
                   subsup(mi("min"), sub(mi("θ"), mi("d")), mo("")), mo("⁡"), sub(mi("L"), mi("d"))), "eq:dann")
    d.equation(row(mi("λ"), par(mi("p")), mo("="), sub(mi("λ"), mt("max")),
                   par(frac(mn(2), row(mn(1), mo("+"), sup(mi("e"), row(mo("−"), mn(10), mi("p"))))), mo("−"), mn(1))),
               "eq:lambda")
    d.p("L<sub>y</sub> is the weighted cross-entropy on source images, L<sub>d</sub> the binary cross-entropy of the "
        "domain, p ∈ [0, 1] the training progress, so that λ rises smoothly from 0 to λ<sub>max</sub> = 0.3. The "
        "discriminator has two hidden layers of 512 units (ReLU, dropout 0.3). Target images are the unlabeled images of "
        "four PAD folds; the fifth fold is the test set. Source and target images get the same geometric augmentation "
        "and mirrored borders, so that black corners cannot reveal the domain. A second run with λ<sub>max</sub> = 0.1 "
        "(seed 0) checks the sensitivity.")

    d.heading(2, "Evaluation metrics and uncertainty", label="sec:metrics")
    d.p("All metrics are computed from the 6×6 confusion matrix. For class c with true positives TP<sub>c</sub>, false "
        "negatives FN<sub>c</sub> and false positives FP<sub>c</sub>:")
    tp, fn, fp = sub(mi("TP"), mi("c")), sub(mi("FN"), mi("c")), sub(mi("FP"), mi("c"))
    rc, pr = sub(mi("R"), mi("c")), sub(mi("P"), mi("c"))
    d.equation(row(rc, mo("="), frac(tp, row(tp, mo("+"), fn)), GAP, pr, mo("="), frac(tp, row(tp, mo("+"), fp)), GAP,
                   sub(mi("F"), mi("c")), mo("="), frac(row(mn(2), pr, rc), row(pr, mo("+"), rc))), "eq:prf")
    d.equation(row(mt("BA"), mo("="), frac(mn(1), mi("K")), total(mi("c")), rc, GAP, mt("macro-F1"), mo("="),
                   frac(mn(1), mi("K")), total(mi("c")), sub(mi("F"), mi("c"))), "eq:ba")
    d.p("<b>Balanced accuracy</b> (BA, the mean recall) is the main metric: the classes are very unbalanced (NV is 52% "
        "of ISIC but MEL only 2% of PAD-UFES-20), and BA gives every class the same weight whatever the class mix of the "
        "test set. Macro-F1 also penalises false alarms; per-class recall shows which diseases are missed; the one-vs-"
        "rest AUROC measures ranking quality independently of the decision threshold. The share of the gap recovered by "
        "a method m is:")
    d.equation(row(mt("recovered"), mo("="), frac(row(sub(mt("BA"), mi("m")), mo("−"), sub(mt("BA"), mt("base,PAD"))),
                                                   row(sub(mt("BA"), mt("base,ISIC")), mo("−"),
                                                       sub(mt("BA"), mt("base,PAD"))))), "eq:recovered")
    d.p(f"<b>Uncertainty.</b> Images of one patient are not independent, so confidence intervals use a <b>cluster "
        f"bootstrap</b> {d.cite('cluster_bootstrap')}: patients (ISIC: lesions) are drawn with replacement 1,000 times, "
        "the metric is recomputed from their summed confusion matrices, and the 2.5th and 97.5th percentiles form the "
        "95% interval. Differences between two methods use the same resamples (paired). Every training is repeated with "
        "three seeds; values are means over seeds, and the intervals are for that mean.")

    d.heading(2, "Explaining predictions: Grad-CAM and CAM")
    d.p(f"Grad-CAM {d.cite('gradcam')} weighs each channel A<sup>k</sup> of the last feature map by the average gradient "
        "of the class score and keeps the positive part:")
    ak = subsup(mi("α"), mi("k"), mi("c"))
    d.equation(row(ak, mo("="), frac(mn(1), row(mi("h"), mi("w"))), total(row(mi("i"), mo(","), mi("j"))),
                   frac(row(mo("∂"), sub(mi("z"), mi("c"))), row(mo("∂"), subsup(mi("A"), row(mi("i"), mi("j")), mi("k")))),
                   GAP, sup(mi("L"), mi("c")), mo("="), mi("ReLU"), mo("⁡"), par(total(mi("k")), ak,
                                                                               sup(mi("A"), mi("k")))), "eq:gradcam")
    d.p("The 7×7 result is enlarged bilinearly and divided by its maximum. For a network that ends in global average "
        f"pooling and one linear layer, Grad-CAM reduces to the class activation map (CAM) {d.cite('cam')}:")
    d.equation(row(sub(mi("z"), mi("c")), mo("="), total(mi("k")), sub(mi("w"), row(mi("c"), mi("k"))),
                   frac(mn(1), row(mi("h"), mi("w"))), total(row(mi("i"), mo(","), mi("j"))),
                   subsup(mi("A"), row(mi("i"), mi("j")), mi("k")), mo("+"), sub(mi("b"), mi("c")), mo("⇒"), ak, mo("="),
                   frac(sub(mi("w"), row(mi("c"), mi("k"))), row(mi("h"), mi("w")))), "eq:cam")
    d.p("The two maps differ only by a constant factor, which the normalisation removes. The application uses this: the "
        "CAM is computed inside the exported model, so the phone needs no gradients. Because no lesion masks exist, the "
        "maps are summarised by descriptive measures: <i>centre focus</i> (share of the map inside the central disc of "
        "radius 0.5, divided by the disc's share of the area; 1 = uniform), <i>peripheral attention</i> (the same for "
        "radius above 0.9), <i>normalised entropy</i> (1 = spread out) and the overlap (IoU) of the strongest 20% region "
        "with the baseline's.")

    d.heading(2, "Comparing feature distributions")
    d.p(f"To see whether a method really makes the two domains similar, the 1280-element features of ISIC test and "
        f"held-out PAD images are compared. A logistic regression learns to tell the domains apart (5-fold, no patient "
        f"or lesion in both parts); with test error ε the proxy A-distance {d.cite('a_distance', 'dann')} is")
    d.equation(row(sub(mi("d"), mi("A")), mo("="), mn(2), par(mn(1), mo("−"), mn(2), mi("ε"))), "eq:adist")
    d.p(f"0 means the domains cannot be told apart, 2 that they are fully separable. t-SNE {d.cite('tsne')} gives a "
        "two-dimensional picture of the same features.")

    d.heading(2, "Rejecting photos without a lesion", label="sec:rejection")
    d.p("A six-class classifier always answers with one of its six classes, even for a car. Two methods were built.")
    d.p(f"<b>Energy score</b> (first solution). From the logits {d.cite('energy')}:")
    d.equation(row(mi("E"), par(mi("x")), mo("="), mi("T"), mo("·"), mi("ln"), mo("⁡"), total(mi("k")),
                   sup(mi("e"), row(sub(mi("z"), mi("k")), mo("/"), mi("T")))), "eq:energy")
    d.p("A photo is accepted if E(x) ≥ τ. τ keeps 95% of a set of real lesion photos (MILK10k clinical close-ups not used "
        f"in training), with T = 1; here τ = {f.energy['energy']['threshold']:.3f}.")
    d.p(f"<b>Lesion gate</b> (used by the application). A separate MobileNetV3-Small {d.cite('mobilenetv3')} with one "
        "output learns 'close-up of a skin lesion' against everything else: lesion photos of PAD-UFES-20 and MILK10k "
        f"{d.cite('milk10k')} (half of every batch) against COCO photos {d.cite('coco')}, hands {d.cite('hands11k')}, "
        f"faces {d.cite('fairface')}, skin patches of both and the corners of mole photos. Every source has a fixed share "
        "of the batches, so that large sources do not dominate; blur, low resolution, noise and JPEG are applied to all "
        "classes, so that image quality never tells the class. Training: 5 epochs of 20,000 sampled images, AdamW "
        "3·10<sup>−4</sup>, cosine schedule, binary cross-entropy. The threshold is the highest value that keeps at least "
        "99% of the validation lesion photos of each lesion source, never above 0.5.")

    d.heading(2, "Deployment on Android")
    d.p("The chosen recipe is retrained with the labelled images of all PAD patients and exported to ONNX (opset 17) "
        "together with its preprocessing: the model takes the 256×256 bytes and returns probabilities, six activation "
        "maps and logits. Before a file is accepted, ONNX Runtime must reproduce PyTorch on test inputs. The app names "
        "the model files by their SHA-256 hash, and at start it runs a stored test input and compares with the Python "
        "outputs (probabilities and logits within 0.002, maps within 2% of their maximum, gate probability within "
        f"0.002). {d.ref('fig:appflow')} shows the processing of one photo.")
    d.figure("fig:appflow", "Processing stages of one photo in the Android application.", app_diagram(), width="92%")

    d.heading(2, "Computational complexity and memory")
    b = f.bench
    gate, cls = b["models"]["gate"], b["models"]["classifier"]
    d.table("tab:complexity", f"Cost of each step. Times and memory were measured on the development laptop "
                              f"({b['environment']['cpu']}, CPU only), not on a phone.",
            ["Step", "Operations", "Memory / size", "Measured"], [
        ["Resize of a 2048×1536 photo to 256×256",
         "Separable: ≈ 1536 rows × 256 × 24 taps × 3 + 256 × 256 × 24 × 3 ≈ 33 million multiply-adds",
         "decoded photo ≈ 9 MB, output 196 kB",
         f"{b['preprocessing_ms']:.0f} ms for a {b['preprocessing_photo'][0]}×{b['preprocessing_photo'][1]} JPEG "
         "with the training code"],
        ["Lesion gate", f"{gate['macs'] / 1e6:.1f} million multiply-adds",
         f"{gate['parameters'] / 1e6:.2f} million parameters, {gate['file_mb']:.1f} MB file, "
         f"+{gate['memory_added_mb']:.0f} MB RAM", f"{gate['median_ms']:.1f} ms"],
        ["Classifier + CAM", f"{cls['macs'] / 1e6:.1f} million multiply-adds",
         f"{cls['parameters'] / 1e6:.2f} million parameters, {cls['file_mb']:.1f} MB file, "
         f"+{cls['memory_added_mb']:.0f} MB RAM", f"{cls['median_ms']:.1f} ms"],
        ["Heatmap", "bilinear 7×7 → 256×256: O(256²)", "one float map (256 kB)", "negligible"],
        ["Surround reconstruction (training)", "64 dilations on a 64×64 grid", "one mask", "on GPU, part of training"],
        ["JPEG model (training)", "8×8 DCT, rounding and inverse per block: O(H·W)", "—", "on GPU"],
        ["Cluster bootstrap", "O(B·G·K²) with B = 1000, G ≤ 13,683 groups, K = 6", "G confusion matrices", "seconds"],
    ], num_from=99, widths=["22%", "33%", "25%", "20%"], keep=False)

    d.heading(2, "From theory to code")
    d.table("tab:theory", "Where each concept is implemented.", ["Concept", "Code (file: function or class)"], [
        ["EXIF, centre square, bicubic cache", "domainshift/prepare.py: _load_resize, build_cache"],
        ["Pillow resampling on the phone", "mobile/lib/src/preprocess.dart: _coefficients, resizeBicubic, centreSquare"],
        ["Label harmonisation", "domainshift/labels.py: ISIC_TO_SHARED, PAD_TO_SHARED, normalize_label"],
        ["Grouped, stratified splits", "domainshift/prepare.py: group_folds, assign_isic_splits"],
        ["Class weights, target subsets", "domainshift/data.py: class_weights, sample_target_subset"],
        ["Augmentation", "domainshift/augment.py: GPUAugment (_surround_mask, _fill_border, _theta, _smartphone_chain), "
                         "jpeg_approx, _gaussian_blur, _motion_blur"],
        ["CNN, gradient reversal, discriminator, λ", "domainshift/models.py: Classifier, grad_reverse, "
                                                     "DomainDiscriminator, dann_lambda"],
        ["Training loop, schedule", "domainshift/engine.py: fit, _cosine_warmup; domainshift/train.py: main"],
        ["Metrics, cluster bootstrap", "domainshift/metrics.py: metrics_from_cm, bootstrap_samples"],
        ["Grad-CAM and its statistics", "domainshift/gradcam.py: grad_cam, cam_stats, top_region, iou"],
        ["Proxy A-distance, t-SNE", "domainshift/feature_space.py: proxy_a_distance"],
        ["Energy score, lesion gate", "domainshift/ood.py: energy_score, calibrate_threshold; domainshift/gate.py"],
        ["ONNX export, CAM output", "domainshift/export.py: MobileModel, verify"],
        ["Application flow, self-check", "mobile/lib/src/home_page.dart: analyzeBytes; classifier.dart: selfCheck"],
        ["Heatmap", "mobile/lib/src/heatmap.dart: upsampleCam, blendHeatmap"],
        ["Degradations, cost", "domainshift/robustness.py: degrade; domainshift/benchmark.py"],
    ], num_from=99, widths=["35%", "65%"])

    d.heading(2, "Design choices and alternatives")
    energy = f.energy["energy"]["ood"]
    test = f.gate["test"]
    d.table("tab:choices", "Main choices, the alternatives and the reason.", ["Choice", "Alternative", "Reason or evidence"], [
        ["Anti-aliased bicubic resize", "Nearest, bilinear or bicubic without anti-aliasing",
         f"Residual aliasing {f.resampling['bicubic, anti-aliased']:.3f} against {f.resampling['nearest']:.3f}, "
         f"{f.resampling['bilinear, no anti-aliasing']:.3f} and {f.resampling['bicubic, no anti-aliasing']:.3f} "
         f"({d.ref('sec:resampling-results')})."],
        ["EfficientNet-B0", "Larger EfficientNets or ensembles", f"{cls['file_mb']:.0f} MB and "
         f"{cls['macs'] / 1e6:.0f} million multiply-adds fit a phone; ensembles do not."],
        ["Square-root class weights", "No weights or inverse frequency",
         "Inverse frequency would weigh SCC about 20 times NV; the square root, about 4.5 times. Not compared "
         "experimentally."],
        ["CAM inside the exported model", "Grad-CAM on the phone", "Identical for this head; no gradients needed."],
        ["Separate lesion gate", "Energy or softmax threshold on the classifier; a seventh 'other' class",
         f"On unseen picture kinds the gate rejected {1 - test['imagenette']['accepted']:.1%} and "
         f"{1 - test['flowers']['accepted']:.1%}, the energy score {1 - energy['imagenette']['accepted']:.0%} and "
         f"{1 - energy['flowers']['accepted']:.0%}. A seventh class would need a retrained classifier."],
        ["Fine-tune all layers", "Train only the last layer (--ft_mode head)", "Full fine-tuning was used for all "
         "results; linear probing first is future work."],
    ], num_from=99, widths=["23%", "27%", "50%"], keep=False)


# ------------------------------------------------------------------------------------------- datasets
def datasets(d: Doc, f):
    data, gate = f.data, f.gate["counts"]
    total_of = lambda *keys: sum(sum(gate[k].values()) for k in keys)  # noqa: E731
    d.heading(1, "Datasets and preparation", label="sec:data")
    d.heading(2, "Overview")
    d.table("tab:datasets", "Datasets. Images of the datasets are not stored in the repository, apart from the small "
                            "examples inside figures and two demo crops of one PAD-UFES-20 photo.",
            ["Dataset", "Used for", "Images used", "Format, size", "Licence"], [
        [f"ISIC 2019 training set (HAM10000, BCN_20000, MSK) {d.cite('ham10000', 'isbi2017', 'bcn20000', 'isic2019')}",
         "source domain", f"{data['isic']['n_images']:,} of 25,331 (9.1 GB)",
         f"JPEG; HAM10000 600×450, BCN_20000 1024×1024, MSK various {d.cite('gessert')}", "CC BY-NC 4.0"],
        [f"PAD-UFES-20 {d.cite('padufes20')}", "target domain",
         f"{data['pad']['n_images']:,} ({data['pad']['n_groups']:,} patients, 1,641 lesions)",
         "PNG from different smartphones, sizes and lighting vary", "CC BY 4.0"],
        [f"MILK10k {d.cite('milk10k')}", "gate: lesions", f"{total_of('milk_clinical', 'milk_dermoscopy'):,}",
         "clinical close-ups and dermoscopy", "CC BY-NC 4.0"],
        [f"11k Hands {d.cite('hands11k')}", "gate: not a lesion",
         f"{total_of('hand', 'hand_patch'):,} (photos and skin patches)", "hand photos on white background",
         "academic fair use"],
        [f"FairFace {d.cite('fairface')} (validation split, 0.25 padding)", "gate: not a lesion",
         f"{total_of('face', 'face_patch'):,} (faces and skin patches)", "face crops", "CC BY 4.0"],
        [f"COCO 2017 validation {d.cite('coco')}", "gate: not a lesion", f"{total_of('object'):,}",
         "everyday photos", "annotations CC BY 4.0; images Flickr terms"],
        ["Corners of mole photos (from PAD-UFES-20 and MILK10k)", "gate: not a lesion", f"{total_of('skin_patch'):,}",
         "crops", "as the source"],
        ["Imagenette; TensorFlow flower photos", "gate: test only",
         f"{total_of('imagenette'):,}; {total_of('flowers'):,}", "JPEG", "Apache-2.0 repository; not stated"],
    ], num_from=99, widths=["30%", "13%", "18%", "23%", "16%"], keep=False)
    d.p("<b>Links.</b> ISIC 2019: https://challenge.isic-archive.com/landing/2019/ (copy used: Kaggle "
        "salviohexia/isic-2019-skin-lesion-images-for-classification). PAD-UFES-20: "
        "https://data.mendeley.com/datasets/zr7vgbcyr2/1 (copy used: Kaggle mahdavi1202/skin-cancer). MILK10k: "
        "https://doi.org/10.34970/648456. 11k Hands: Kaggle shyambhu/hands-and-palm-images-dataset. FairFace: "
        "https://huggingface.co/datasets/HuggingFaceM4/FairFace. COCO: https://cocodataset.org. Imagenette: "
        "https://github.com/fastai/imagenette. Flowers: "
        "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz.", cls="small")

    d.heading(2, "Label harmonisation")
    d.table("tab:labels", "The six shared classes and the original labels.",
            ["Shared class", "Meaning", "Group", "ISIC 2019", "PAD-UFES-20"], [
        ["AK", "actinic keratosis", "pre-cancerous", "AK", "ACK"], ["BCC", "basal cell carcinoma", "cancer", "BCC", "BCC"],
        ["MEL", "melanoma", "cancer", "MEL", "MEL"], ["NV", "melanocytic nevus (mole)", "benign", "NV", "NEV"],
        ["SCC", "squamous cell carcinoma", "cancer", "SCC", "SCC"],
        ["BKL", "benign keratosis-like lesion", "benign", "BKL", "SEK"],
    ], num_from=99, widths=["14%", "32%", "18%", "18%", "18%"])
    d.p(f"Dermatofibroma and vascular lesions of ISIC have no PAD-UFES-20 counterpart and are removed (492 images). The "
        f"match is approximate: ISIC BKL also contains solar lentigo and lichen-planus-like keratosis "
        f"{d.cite('isic2019')}, while PAD-UFES-20 SEK is seborrheic keratosis only. In PAD-UFES-20, 58.4% of the lesions "
        f"are biopsy-proven, including all skin cancers {d.cite('padufes20')}.")

    d.heading(2, "Preparation steps")
    d.ul(["Scan the image files and read the labels (ISIC: one-hot ground-truth table; PAD-UFES-20: metadata.csv).",
          "Attach the group of every image: ISIC lesion_id, PAD-UFES-20 patient_id; an ISIC image without a lesion_id "
          f"forms its own group ({data['isic']['images_without_lesion_id']:,} images).",
          "Map the labels onto the shared classes and drop the others.",
          "Decode every image once (EXIF orientation, RGB, centre square, bicubic 256×256) into a uint8 array on disk, "
          "which is memory-mapped during training.",
          "Assign the splits, check that no group is in two partitions, and write one manifest (CSV) per dataset."],
         ordered=True)

    d.heading(2, "Splits and leakage control", label="sec:splits")
    d.p("<b>Leakage</b> means that information about test images reaches training, for example two photos of the same "
        "patient on both sides, which inflates results. Splits are therefore made on groups, stratified by class "
        "(scikit-learn StratifiedGroupKFold, seed 42): ISIC 2019 in ten parts, two for testing, one for validation and "
        "seven for training; PAD-UFES-20 in five folds by patient. Adapted models are trained on four folds and tested on "
        "the fifth, so over five rounds every smartphone image is tested exactly once by a model that never saw its "
        f"patient. Groups in more than one partition: ISIC {data['isic']['groups_in_more_than_one_partition']}, "
        f"PAD-UFES-20 {data['pad']['groups_in_more_than_one_partition']}. ISIC has no patient identifier, so its split "
        "is by lesion.")
    isic, pad = data["isic"]["counts"], data["pad"]["counts"]
    isic_rows = [[c] + [f"{v:,}" for v in n] + [f"{sum(n):,}"] for c, n in isic.items()]
    isic_rows.append(["Total"] + [f"{sum(n[i] for n in isic.values()):,}" for i in range(3)]
                     + [f"{sum(map(sum, isic.values())):,}"])
    d.table("tab:isicsplit", "ISIC 2019 images per class and split.", ["Class", "Train", "Validation", "Test", "Total"],
            isic_rows)
    pad_rows = [[c] + [str(v) for v in n] + [f"{sum(n):,}"] for c, n in pad.items()]
    pad_rows.append(["Total"] + [str(sum(n[i] for n in pad.values())) for i in range(5)]
                    + [f"{sum(map(sum, pad.values())):,}"])
    d.table("tab:padsplit", "PAD-UFES-20 images per class and patient fold.",
            ["Class", "Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Total"], pad_rows)
    d.p("The lesion gate uses its own split of 70/10/20% by patient (PAD-UFES-20), lesion (MILK10k), person (hands) or "
        f"image (faces, COCO), with {sum(v['train'] for v in gate.values()):,} training images.")

    d.heading(2, "Class distribution")
    d.p("The two domains differ not only in appearance but also in the class mix: nevi dominate ISIC, while actinic "
        f"keratoses and basal cell carcinomas dominate PAD-UFES-20 ({d.ref('fig:classes')}). This matters for DANN "
        f"({d.ref('sec:dann-results')}).")
    d.figure("fig:classes", "Share of each class in the two datasets (six shared classes).",
             RESULT / "report" / "fig_class_distribution.png", width="72%")

    d.heading(2, "Representative images")
    d.grid("fig:samples", "Typical, difficult and failure-prone images. Top row ISIC 2019 test, bottom row PAD-UFES-20.",
           [(example_panel("examples_isic.png", 1), "NV: ordinary dermoscopic image"),
            (example_panel("examples_isic.png", 4), "BCC: faint lesion, dark corners"),
            (example_panel("examples_isic.png", 6), "SCC: small circular field of view (misread by most models)"),
            (example_panel("examples_isic.png", 9), "BCC: hairs across the lesion"),
            (example_panel("examples_pad.png", 0), "NV: ordinary phone photo (all models right)"),
            (example_panel("examples_pad.png", 5), "BCC: surgical pen marks (difficult)"),
            (example_panel("examples_pad.png", 6), "AK: sun-damaged skin with many spots (all models wrong)"),
            (example_panel("examples_pad.png", 7), "BKL: hairs and a pale background")], columns=4, width="96%")


# ------------------------------------------------------------------------------------------- implementation
def implementation(d: Doc, f):
    b = f.bench
    d.heading(1, "Implementation", label="sec:impl")
    d.heading(2, "Languages, libraries and hardware", label="sec:impl-env")
    d.table("tab:env", "Software and hardware.", ["Where", "Versions and hardware"], [
        ["Training and evaluation", "Python 3.13 on Google Colab with a GPU runtime; PyTorch and torchvision of that "
                                    "runtime (minimum versions in requirements.txt); NumPy, pandas, scikit-learn, "
                                    "Pillow, Matplotlib, ONNX, ONNX Runtime."],
        ["Development laptop", f"Windows 10 Education (10.0.19045), {b['environment']['cpu']}, 7.9 GB RAM, no GPU. "
                               f"Python {b['environment']['python']}, PyTorch 2.7.1 (CPU), ONNX Runtime "
                               f"{b['environment']['onnxruntime']}, NumPy {b['environment']['numpy']}, Pillow "
                               f"{b['environment']['pillow']}."],
        ["Android application", "Flutter 3.44.2 (Dart 3.12.2); flutter_onnxruntime 1.9.0 with onnxruntime-android "
                                "1.28.0; image 4.13.1, image_picker 1.2.4, path_provider 2.1.6, crypto 3.0.8; Java 17, "
                                "Gradle 9.1.0, Android Gradle Plugin 9.0.1, Kotlin 2.3.20; compileSdk 36, minSdk 24, "
                                "targetSdk 36."],
        ["Test device", "Android emulator (API 36, x86_64, 2 CPU cores, 2 GB RAM). The application has not yet been "
                        "tried on a physical phone."],
    ], num_from=99, widths=["22%", "78%"], keep=False)

    d.heading(2, "Architecture and directory structure")
    d.p("The Python package <code>domainshift</code> holds the study; each stage is a command-line module that writes its "
        "outputs into a run directory, so a stage can be repeated alone. <code>mobile/</code> is a separate Flutter "
        "project that only needs the exported model files.")
    d.listing("lst:tree", "Repository layout.", """
domainshift/    research code (data, augmentation, models, training, metrics, analysis, export, gate, robustness)
scripts/        notebook builders, dataset inspection, augmentation preview, synthetic data, predict_photo.py
tests/          unit tests and a smoke test of the whole pipeline on synthetic data
mobile/         Flutter application: lib/ (Dart), test/, integration_test/, assets/model/, build_apk.ps1
release/        ready-to-install APK (arm64)
result/         result files of the experiments (tables, figures, predictions, gate, robustness, benchmark)
ceng471/        course report, slides, study guide, demo photos and the scripts that build them
colab_*.ipynb   Colab notebooks for the full study, the lesion gate and the robustness evaluation
""")
    d.table("tab:files", "Main modules and what they do.", ["Module", "Role"], [
        ["prepare.py", "Read both datasets, harmonise labels, split by group, build the 256×256 cache."],
        ["augment.py", "GPU augmentation: evaluation, standard and smartphone modes."],
        ["models.py, engine.py, train.py", "Classifier, gradient reversal, training loop, the four methods."],
        ["pipeline.py, protocol.py", "Run all stages for all seeds and folds; redo outdated runs."],
        ["metrics.py, evaluate.py, report.py", "Metrics, bootstrap, stand-alone evaluation, tables and figures."],
        ["gradcam.py, feature_space.py", "Where the models look; how far apart the domains are."],
        ["export.py, gate.py, ood.py", "ONNX export; lesion gate; energy-score rejection."],
        ["robustness.py, benchmark.py", "Degradation study; parameters, operations, time and memory."],
        ["writeup.py", "Writes docs/REPORT.md from the result files."],
        ["mobile/lib/src/", "preprocess.dart, classifier.dart, gate.dart, ood.dart, heatmap.dart, home_page.dart."],
    ], num_from=99, widths=["32%", "68%"], keep=False)

    d.heading(2, "Input and output formats")
    d.table("tab:io", "Formats passed between the stages.", ["Item", "Format"], [
        ["Raw data", "ISIC: JPEG images and ground-truth CSV; PAD-UFES-20: PNG images and metadata.csv."],
        ["Prepared data", "One uint8 array (N, 256, 256, 3) per dataset (.npy), a manifest CSV with image id, class, "
                          "group and split or fold, and prep_meta.json."],
        ["Training run", "model.pt (weights and architecture), config.json, history.csv, preds_*.npz (probabilities, "
                         "labels, image index, group), metrics.json, done.json."],
        ["Analysis", "CSV tables, JSON summaries and PNG figures in result/report, result/gradcam, result/features."],
        ["Exported classifier", "skin_lesion.onnx: input uint8 [1,256,256,3]; outputs probabilities [1,6], cam "
                                "[1,6,7,7], logits [1,6]; model_info.json (classes, recipe, performance, hashes), "
                                "parity.json (test input and expected outputs)."],
        ["Lesion gate", "gate.onnx: same input; output lesion_probability [1,1]; gate_info.json (threshold, rates), "
                        "gate_parity.json."],
        ["Application", "Input: a JPEG or PNG from camera or gallery. Output: the screen; the release build has no "
                        "Internet permission, so nothing can leave the phone."],
    ], num_from=99, widths=["22%", "78%"], keep=False)

    d.heading(2, "Configuration")
    d.p("Every setting is a command-line option with a default; the values of each run are stored in its config.json.")
    d.table("tab:config", "Main parameters (defaults used for the reported results).",
            ["Option", "Value", "Meaning"], [
        ["--method", "baseline, smartphone_aug, finetune, dann", "training recipe (train.py)"],
        ["--arch", "efficientnet_b0", "backbone (EfficientNet or ResNet)"],
        ["--img_size / cache", "224 / 256", "network input / stored image side"],
        ["--epochs, --lr", "15, 3e-4 (fine-tuning 10, 5e-5)", "optimisation"],
        ["--batch_size, --weight_decay, --dropout", "64, 1e-4, 0.2", "optimisation and regularisation"],
        ["--class_weights", "sqrt", "loss weights"],
        ["--smartphone_p", "0.7", "share of samples with the smartphone chain"],
        ["--subset_size", "5, 10, 20, 50, all", "labelled target images per class"],
        ["--dann_lambda", "0.3 (also 0.1)", "maximum gradient-reversal weight"],
        ["--seeds, --folds", "0 1 2; 0–4", "repetitions and patient folds (pipeline.py)"],
    ], num_from=99, widths=["33%", "30%", "37%"])

    d.heading(2, "Installation, running and a worked example", label="sec:example")
    d.p(f"The full commands are in {d.ref('app:repro')}. The quickest way to see the processing stages on a computer "
        "needs only NumPy, Pillow and ONNX Runtime:")
    d.raw("<pre>pip install numpy pillow onnxruntime\n"
          "python scripts/predict_photo.py ceng471/demo/lesion.jpg\n\n"
          "photo: lesion.jpg (512 x 512)\n"
          "lesion gate: 1.0000 (threshold 0.5) -&gt; accepted\n"
          "  NV   100.0%\n"
          "  ...\n"
          "stages saved to lesion_stages.png</pre>")
    d.p(f"{d.ref('fig:demo')} is the picture it saves. The demo photo is a crop of a PAD-UFES-20 image, which was part of "
        "the training data of the application's model: it illustrates the stages, not the accuracy. "
        "<code>ceng471/demo/healthy_skin.jpg</code> (skin next to the mole) is rejected by the gate.")
    d.figure("fig:demo", "Stages of one photo: original, centre square, network input, 7×7 class activation map, "
                         "heatmap and class probabilities.", FIGURES / "fig_demo_stages.png")
    d.p("The application is installed from release/skin-lesion-classifier-arm64-v8a.apk (or built with "
        f"mobile/build_apk.ps1). {d.ref('fig:app')} shows it on the test emulator, with the same demo photos.")
    d.grid("fig:app", "The Android application on the emulator: start screen with the measured error rate and "
                      "self-check; healthy skin rejected; heatmap; class scores. The time line under the scores is cut "
                      "off, because the emulator is far slower than a phone.",
           [(FIGURES / "app_start.png", "(a) start"), (FIGURES / "app_reject.png", "(b) rejected"),
            (FIGURES / "app_heatmap.png", "(c) heatmap"), (FIGURES / "app_scores.png", "(d) scores")],
           columns=4, width="100%")

    d.heading(2, "External code, models and licences")
    d.p(f"The only adapted source code is the resampling of Pillow (MIT-CMU), ported to Dart. The EfficientNet-B0 and "
        f"MobileNetV3-Small architectures and ImageNet weights come from torchvision (BSD-3). The libraries and their "
        f"licences are listed in {d.ref('tab:repos')} and in THIRD_PARTY_NOTICES.md; the dataset licences are in "
        f"{d.ref('tab:datasets')} (ISIC 2019 and MILK10k are non-commercial).")
