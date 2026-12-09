"""Likely questions of the presentation's question-and-answer session, with short answers (used by study_guide.py)."""
from __future__ import annotations

from common import CLASSES, per_class_metrics
from report_results import predicted_share


def build_questions(f) -> list[tuple[str, list[tuple[str, str]]]]:
    m = f.methods
    base, aug, dann = m.loc["baseline"], m.loc["smartphone_aug"], m.loc["dann"]
    k5, full, low = m.loc["ft_baseline_k5"], m.loc["ft_smartphone_aug_kall"], m.loc["dann_l0.1"]
    gap = f.gap.loc["Balanced accuracy"]
    best = per_class_metrics("ft_smartphone_aug_kall")
    mel = CLASSES.index("MEL")
    pad = f.data["pad"]
    nv_true = sum(pad["counts"]["NV"]) / pad["n_images"]
    summary, test, energy = f.gate["summary"], f.gate["test"], f.energy["energy"]["ood"]
    res, bench = f.resampling, f.bench
    cls, gate = bench["models"]["classifier"], bench["models"]["gate"]

    return [
        ("The problem and the data", [
            ("What is your project about, in one sentence?",
             "We measure how much a skin-lesion classifier trained on dermoscopy loses on phone photos, try to recover it, "
             "and run the result on Android with a check that refuses photos without a lesion."),
            ("What are the input and the output of the system?",
             "Input: one colour photo. Output: either 'no skin lesion found', or a probability for each of six diagnoses "
             "and a heatmap of the regions behind the top one."),
            ("Why these two datasets?",
             "ISIC 2019 is the large standard dermoscopy collection; PAD-UFES-20 is a public set of phone photos with "
             "patient identifiers and biopsy-proven cancers. They share six diagnoses."),
            ("Why did you remove some ISIC classes?",
             "Dermatofibroma and vascular lesions do not exist in PAD-UFES-20 and 'unknown' is no diagnosis. A method "
             "cannot be compared on classes that only one domain has."),
            ("What is data leakage and how did you prevent it?",
             "Information about test data reaching training, for example photos of one patient on both sides. We split by "
             "patient (PAD) and by lesion (ISIC), and the code stops if a group appears twice."),
            ("Why is ISIC split by lesion and not by patient?",
             "ISIC 2019 gives no patient identifier. This is a limitation: two lesions of one patient could be split."),
        ]),
        ("Image processing", [
            ("What happens to a photo before the network sees it?",
             "EXIF rotation, RGB, centre square, anti-aliased bicubic resize to 256×256, then bilinear to 224×224, "
             "division by 255 and normalisation with the ImageNet mean and standard deviation."),
            ("What is aliasing, and why does your resize avoid it?",
             "Detail finer than the new grid reappears as false patterns. Pillow stretches the cubic kernel by the shrink "
             f"factor, which low-pass filters while resampling: on a zone plate the residual is "
             f"{res['bicubic, anti-aliased']:.3f}."),
            ("Is bicubic interpolation itself anti-aliasing?",
             f"No. Bicubic without stretching left {res['bicubic, no anti-aliasing']:.3f}, even more than bilinear "
             f"({res['bilinear, no anti-aliasing']:.3f}). The anti-aliasing comes from widening the kernel."),
            ("Why a centre square instead of stretching the photo to a square?",
             "Stretching changes shapes, and shape (asymmetry, border) matters in skin lesions. Cropping keeps the "
             "proportions; the app asks for a close-up with the lesion in the middle."),
            ("How is the black ring of the dermatoscope removed in the augmentation?",
             "Near-black pixels (largest channel below 0.12) connected to the border are found by morphological "
             "reconstruction on a 64×64 grid, then filled with skin colour and texture and blended with a blurred mask."),
            ("Why not simply threshold dark pixels?",
             "That would also paint over dark lesions and hairs. Only the dark region connected to the border is the "
             "ring, and nothing near the centre may be painted."),
            ("How do you simulate JPEG compression?",
             "Convert to YCbCr, halve the colour resolution, transform 8×8 blocks with the DCT, round the coefficients with "
             "a quantisation table scaled by the quality, and invert."),
            ("What do the other augmentation steps imitate?",
             "Zoom out: a larger distance; colour gains: white balance; gamma and brightness: exposure; a brightness ramp: "
             "side light; a bright spot: glare; blur: focus and hand shake; downscaling: a weak camera; noise: the "
             "sensor."),
        ]),
        ("The network and training", [
            ("What is a convolutional layer?",
             "Small learned filters slid over the image or the previous feature maps; each output map shows where one "
             "pattern occurs."),
            ("Why EfficientNet-B0?",
             f"Good accuracy for its size: {cls['parameters'] / 1e6:.1f} million parameters and "
             f"{cls['macs'] / 1e6:.0f} million multiply-adds, a {cls['file_mb']:.0f} MB file that a phone runs easily."),
            ("What is transfer learning and why use it?",
             "Start from weights trained on ImageNet, which already detect edges, textures and shapes, and continue on "
             "skin images. Our data is far too small to learn all of that from nothing."),
            ("Which loss, and why class weights?",
             "Cross-entropy weighted by the square root of inverse class frequency, so that rare diagnoses matter. The "
             "full inverse frequency would overweight them strongly."),
            ("Why warm-up and a cosine schedule?",
             "The first steps are small so that the new output layer does not damage the pretrained weights; then the "
             "rate falls smoothly, which lets the model settle."),
            ("Which weights did you keep at the end of training?",
             "Baseline and augmentation: the epoch with the best ISIC validation balanced accuracy. Fine-tuning and DANN: "
             "the last epoch. Phone labels never chose a model."),
            ("Why three seeds?",
             "Random initialisation, order and augmentation change the result. The mean over seeds is more reliable, and "
             "the augmentation effect did vary between seeds."),
        ]),
        ("Evaluation", [
            ("Why balanced accuracy and not accuracy?",
             "The classes are very unbalanced; accuracy rewards guessing the common class. Balanced accuracy is the mean "
             "recall, so every diagnosis counts the same."),
            ("Precision and recall for melanoma: what do they mean here?",
             f"Recall: the share of melanomas that are found ({best['recall'][mel]:.2f} with the app's recipe). "
             f"Precision: the share of 'melanoma' answers that are right ({best['precision'][mel]:.2f}). Missing a "
             "cancer is worse than a false alarm, but false alarms also cause harm."),
            ("How did you get confidence intervals, and why a cluster bootstrap?",
             "Resample patients (or lesions) with replacement 1,000 times and recompute the metric; the 2.5th and 97.5th "
             "percentiles are the interval. Photos of one patient are not independent, so we resample patients, not "
             "photos."),
            ("What is a paired difference?",
             "Both methods are scored on the same resample and the difference is taken each time, which removes the "
             "variation that both share."),
            ("What does AUROC add to recall?",
             "It measures how well the scores rank images of a class above others, whatever threshold is used."),
        ]),
        ("Results and adaptation", [
            ("How large is the domain gap?",
             f"Balanced accuracy {gap.in_domain:.3f} on dermoscopy and {gap.cross_domain:.3f} on phones: "
             f"{gap.gap_abs:.3f}, 95% interval {gap.gap_lo:.3f} to {gap.gap_hi:.3f}."),
            ("Why does the baseline fail on phone photos?",
             "Likely a mix: phone photos lack the structures a dermatoscope shows, have other light and background, and "
             "the patients and class mix differ. We did not separate these causes."),
            ("Does augmentation alone help?",
             f"Yes, modestly: {base.ba:.3f} to {aug.ba:.3f} without any phone data, and dermoscopy accuracy stays."),
            ("Why does fine-tuning help more?",
             "Real labelled phone photos show the true appearance, including what augmentation cannot imitate. Even five "
             f"per class (from the baseline) give {k5.ba:.3f}."),
            ("Why does fine-tuning lower dermoscopy accuracy?",
             f"Training continues on phone images only, so some source knowledge is forgotten "
             f"({base.isic_test_ba:.2f} to about {full.isic_test_ba:.2f})."),
            ("How does DANN work?",
             "A discriminator learns to say which domain the features come from; a gradient-reversal layer multiplies its "
             "gradient by −λ before it reaches the feature extractor, which therefore learns features that confuse the "
             "discriminator, while the label head still learns the diagnoses from dermoscopy."),
            ("Why did DANN fail?",
             f"Likely because the class mix differs: aligning the whole distributions pushes phone images towards nevi "
             f"({predicted_share('dann')[CLASSES.index('NV')]:.0%} called nevus, true {nv_true:.0%}). We did not test this "
             "explanation separately."),
            ("Why did you not tune λ on the phone data?",
             "That needs phone labels, which breaks the unsupervised setting and would make the comparison unfair."),
            ("Is a smaller λ better?",
             f"λ = 0.1 hurt less ({low.ba:.3f} against {dann.ba:.3f}) but was not clearly better than the baseline; only "
             "one seed."),
        ]),
        ("Explaining the model", [
            ("How does Grad-CAM work?",
             "Average the gradient of the class score over each channel of the last feature maps, sum the maps with these "
             "weights, keep the positive part and enlarge it to the image."),
            ("How is it related to CAM in your network?",
             "With global average pooling and one linear layer they are identical up to a constant, so the app computes "
             "the CAM inside the exported model without gradients."),
            ("If the heatmap is on the lesion, is the answer right?",
             "No. It shows where the evidence is, not whether it is correct: DANN looks at the centre and still fails."),
        ]),
        ("Rejection and the app", [
            ("Why can the softmax not detect non-lesion photos?",
             "It always shares 100% between six diseases, and a network that has seen only lesions can be very confident "
             "about anything."),
            ("Energy score or lesion gate?",
             f"The energy score rejected {1 - energy['imagenette']['accepted']:.0%} of Imagenette and "
             f"{1 - energy['flowers']['accepted']:.0%} of flowers, the gate {1 - test['imagenette']['accepted']:.1%} and "
             f"{1 - test['flowers']['accepted']:.1%}, while accepting {summary['lesion_accepted']:.0%} of lesion photos."),
            ("How was the gate trained and how was its threshold chosen?",
             "MobileNetV3-Small; lesion photos fill half of every batch, the rest are hands, faces, skin patches and "
             "everyday photos. The threshold is the highest value that keeps 99% of the validation lesions of every "
             "source, never above 0.5."),
            ("Why add blur, noise and JPEG to all classes of the gate?",
             "Otherwise the network could use picture quality as a shortcut, for example 'sharp means lesion'."),
            ("How do you know the phone computes the same as Python?",
             "The resize is a byte-exact port on PNG tests, the rest of the preprocessing is inside the ONNX file, export "
             "checks compare ONNX Runtime with PyTorch, and at start the app reruns a stored input (tolerance 0.002)."),
            ("Why does the app have no Internet permission?",
             "Skin photos are health data; without the permission nothing can leave the phone."),
            ("How fast is it?",
             f"On a laptop CPU: gate {gate['median_ms']:.0f} ms, classifier {cls['median_ms']:.0f} ms, preparing a "
             f"12-megapixel JPEG {bench['preprocessing_ms']:.0f} ms. It has not been timed on a physical phone."),
        ]),
        ("Your work", [
            ("What did you implement yourselves and what is external?",
             "Ours: data loaders, label mapping, splits, augmentation, DANN parts, training and evaluation code, bootstrap, "
             "Grad-CAM, gate data and training, degradation study, the Dart resize port and the app. External: PyTorch, "
             "torchvision networks and ImageNet weights, scikit-learn, Pillow, ONNX Runtime, Flutter packages."),
            ("What would you do next?",
             "Test on newly collected phone photos and real phones, mix dermoscopy images into fine-tuning, and try an "
             "alignment method that accounts for the class mix."),
        ]),
    ]
