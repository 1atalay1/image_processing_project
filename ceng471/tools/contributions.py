"""Who is responsible for what: the single source of the contribution tables of the report.

The two core task lists follow the team's agreed split. Work done beyond that list (marked ``extra``) is divided between
the two members. ``files`` are the parts of the repository each item lives in.
"""
from __future__ import annotations

# (title, what was done and why, files, extra?)
PERSON_1 = [
    ("Dataset preparation",
     "Located both datasets, wrote the loader that reads the ISIC one-hot ground truth and the PAD-UFES-20 metadata, "
     "applied the EXIF orientation and cached every image once as a 256×256 uint8 array, so that all experiments see "
     "the same pixels.",
     "domainshift/prepare.py, scripts/inspect_datasets.py", False),
    ("Label harmonisation",
     "Mapped the two label sets onto the six shared classes (ACK→AK, NEV→NV, SEK→BKL; DF, VASC and UNK removed) and "
     "documented where the match is only approximate.",
     "domainshift/labels.py", False),
    ("Patient-level splits",
     "Split PAD-UFES-20 into five stratified folds grouped by patient and ISIC 2019 into 70/10/20 grouped by lesion, "
     "with an assertion that no group appears in two parts (no leakage).",
     "domainshift/prepare.py (group_folds, assign_isic_splits)", False),
    ("Baseline CNN training on ISIC 2019",
     "EfficientNet-B0 with ImageNet start, square-root class weights, AdamW with warm-up and cosine decay, best "
     "checkpoint on the ISIC validation split, three seeds.",
     "domainshift/models.py (Classifier), domainshift/engine.py, domainshift/train.py", False),
    ("Evaluation script and in-domain results",
     "Balanced accuracy, macro-F1, per-class precision/recall/F1 and AUROC from confusion matrices; stored predictions "
     "of every run; in-domain results on the ISIC test split.",
     "domainshift/metrics.py, domainshift/evaluate.py, domainshift/report.py", False),
    ("Confidence intervals",
     "Cluster bootstrap over patients and lesions (1,000 resamples), paired intervals for differences between methods, "
     "averaging over seeds.",
     "domainshift/metrics.py (bootstrap_samples)", True),
    ("Experiment pipeline and reproducibility",
     "One command runs all stages; finished runs are skipped, outdated ones archived (protocol versions); Colab "
     "notebook; unit and smoke tests on synthetic data.",
     "domainshift/pipeline.py, protocol.py, colab_pipeline.ipynb, scripts/, tests/", True),
    ("Training preprocessing on the phone",
     "Ported Pillow's anti-aliased bicubic resampling to Dart, byte-exact on PNG test cases, so that the app feeds the "
     "model the same pixels as training.",
     "mobile/lib/src/preprocess.dart, mobile/tool/make_goldens.py, mobile/test/preprocess_test.dart", True),
    ("Lesion gate (data and training)",
     "Collected lesion and non-lesion pictures (hands, faces, skin patches, objects), trained a MobileNetV3-Small that "
     "decides whether a photo shows a skin lesion, chose its threshold on validation data and measured it on test data.",
     "domainshift/gate.py, colab_gate.ipynb, scripts/build_gate_notebook.py", True),
    ("Robustness and cost measurements",
     "Degradation study (noise, blur, contrast, exposure, colour cast, resolution, JPEG, background clutter) and "
     "measurements of run time, memory and size.",
     "domainshift/robustness.py, domainshift/benchmark.py, colab_robustness.ipynb", True),
]

PERSON_2 = [
    ("Smartphone-style augmentation",
     "Designed and implemented the GPU augmentation that imitates phone photography: removal of the black dermoscope "
     "surround, wider framing, colour cast, uneven light, glare, blur, resolution loss, noise and JPEG artefacts.",
     "domainshift/augment.py, scripts/visualize_aug.py", False),
    ("Fine-tuning experiments",
     "Fine-tuned the baseline and the augmentation model on k = 5, 10, 20, 50 labelled smartphone images per class and "
     "on all labelled pool images, always testing on unseen patients.",
     "domainshift/train.py (finetune), domainshift/data.py (sample_target_subset)", False),
    ("DANN implementation",
     "Gradient-reversal layer, domain discriminator and λ schedule; training with unlabeled smartphone images; "
     "sensitivity run with λ = 0.1.",
     "domainshift/models.py (grad_reverse, DomainDiscriminator, dann_lambda), domainshift/engine.py", False),
    ("Cross-domain results",
     "Evaluated every method on PAD-UFES-20 (zero-shot and out-of-fold), measured the domain gap and how much of it "
     "each method recovers.",
     "domainshift/report.py, result/report/", False),
    ("Grad-CAM analysis",
     "Grad-CAM for all methods on both domains with descriptive statistics (centre focus, peripheral attention, "
     "entropy, overlap with the baseline) and example figures.",
     "domainshift/gradcam.py, result/gradcam/", False),
    ("Feature-space analysis",
     "t-SNE of the pooled features and the proxy A-distance, to see whether a method actually aligns the two domains.",
     "domainshift/feature_space.py, result/features/", True),
    ("Model export",
     "ONNX export with the preprocessing inside the graph, class activation maps as an extra output, and automatic "
     "checks that ONNX Runtime reproduces PyTorch.",
     "domainshift/export.py", True),
    ("Android application",
     "Flutter app that takes or picks a photo, runs the models on the phone, shows class probabilities and the heatmap "
     "and checks at start that the phone reproduces the Python outputs.",
     "mobile/lib/ (main, home_page, classifier, model_info, heatmap)", True),
    ("Rejection of unrelated photos",
     "Energy-score threshold calibrated on lesion photos (first solution) and integration of the lesion gate in the app.",
     "domainshift/ood.py, mobile/lib/src/ood.dart, mobile/lib/src/gate.dart", True),
    ("APK build, device tests and user guide",
     "Build script for the APK, tests on an Android emulator and the guide for using the app.",
     "mobile/build_apk.ps1, mobile/integration_test/, USER_GUIDE.md, release/", True),
]

# the seven kinds of contribution the course guidelines list: (category, person 1, person 2)
CATEGORIES = [
    ("Research", "datasets and licences, evaluation statistics, gate data sources",
     "augmentation, fine-tuning and DANN literature, Grad-CAM, rejection of unrelated photos"),
    ("Data preparation", "label harmonisation, grouped splits, image cache, gate pictures",
     "labelled target subsets, unlabeled target pool, demo photos"),
    ("Algorithm design", "split and evaluation protocol, gate and its threshold rule, degradation model",
     "smartphone augmentation, DANN, heatmap and app decision flow"),
    ("Coding", "preparation, baseline training, metrics, pipeline, gate, robustness, phone preprocessing, tests",
     "augmentation, fine-tuning and DANN, Grad-CAM, features, export, app"),
    ("Experiments", "in-domain runs and results, gate, degradation and cost measurements",
     "augmentation, fine-tuning and DANN runs, cross-domain results, Grad-CAM, app tests"),
    ("Documentation", "datasets, preprocessing, evaluation and gate sections; reproduction instructions",
     "adaptation, results and application sections; user guide"),
    ("Presentation", "problem, research questions, datasets, preprocessing and its code, baseline, domain gap, "
                     "augmentation and fine-tuning; explains the processing stages in the live demo",
     "related work, DANN, comparison of the methods, lesion gate, application code, conclusions; runs the "
     "application in the live demo"),
]

# learning outcomes of each member, in their own words
LEARNING = {
    1: ["I learned that harmonising the labels and splitting by patient or lesion decide what a test result really "
        "means: a random split would have put images of the same patient in training and test.",
        "I learned why plain accuracy misleads on imbalanced medical data, and why balanced accuracy and a bootstrap "
        "over patients give a fairer score and an honest confidence interval.",
        "I understood aliasing in practice: a plain bilinear shrink creates false patterns, and a widened bicubic filter "
        "removes them.",
        "I saw that a small difference between the training preprocessing and the phone is a domain shift of its own, "
        "so the resize had to be reproduced exactly on Android.",
        "I learned how a second, small network can reject photos that are not skin lesions, and that its test numbers "
        "are optimistic when the test pictures come from the same sources as the training pictures."],
    2: ["I learned to model camera effects as image operations: geometric warps, colour changes, convolution for blur, "
        "noise and the DCT steps of JPEG.",
        "I saw the trade-off between adapting to a new domain and keeping performance on the old one: fine-tuning on "
        "phone photos lowered the dermoscopy accuracy.",
        "I learned that making the feature distributions of two domains similar (DANN) does not guarantee that the "
        "classes are matched, especially when the class mix differs.",
        "I learned what Grad-CAM shows and what it does not, and why it equals CAM for a network that ends in global "
        "average pooling and one linear layer.",
        "I learned how to export a PyTorch model to ONNX, run it on Android and check that the phone gives the same "
        "outputs as Python."],
}
