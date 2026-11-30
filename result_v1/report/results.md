# Results

## 1. Domain gap of the source-only models

The baseline reaches a balanced accuracy of **0.622** on the held-out ISIC 2019 test split (n=4912) but only **0.346** on PAD-UFES-20 smartphone images (n=2298): a drop of 0.276 (44.4% of the in-domain value). Macro-F1 falls from 0.613 to 0.235. 95% patient/lesion-level bootstrap CIs are in the table.

| model | metric | in_domain | in_lo | in_hi | cross_domain | cross_lo | cross_hi | gap_abs | gap_lo | gap_hi | gap_rel_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | Balanced accuracy | 0.622 | 0.590 | 0.654 | 0.346 | 0.313 | 0.378 | 0.276 | 0.229 | 0.320 | 44.376 |
| Baseline (ISIC only) | Macro-F1 | 0.613 | 0.582 | 0.641 | 0.235 | 0.215 | 0.253 | 0.378 | 0.342 | 0.413 | 61.596 |
| Baseline (ISIC only) | Accuracy | 0.750 | 0.731 | 0.767 | 0.238 | 0.218 | 0.260 | 0.512 | 0.484 | 0.539 | 68.213 |
| Smartphone aug. | Balanced accuracy | 0.637 | 0.600 | 0.672 | 0.393 | 0.361 | 0.425 | 0.244 | 0.194 | 0.292 | 38.314 |
| Smartphone aug. | Macro-F1 | 0.614 | 0.580 | 0.645 | 0.296 | 0.277 | 0.316 | 0.318 | 0.277 | 0.354 | 51.738 |
| Smartphone aug. | Accuracy | 0.749 | 0.728 | 0.768 | 0.324 | 0.304 | 0.347 | 0.425 | 0.395 | 0.453 | 56.739 |

### Per-class recall

| model | class | n_in_domain | n_cross_domain | recall_in_domain | recall_cross_domain | drop | drop_lo | drop_hi |
|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | AK | 162 | 730 | 0.451 | 0.048 | 0.403 | 0.297 | 0.507 |
| Baseline (ISIC only) | BCC | 689 | 845 | 0.765 | 0.209 | 0.555 | 0.494 | 0.617 |
| Baseline (ISIC only) | MEL | 784 | 52 | 0.666 | 0.500 | 0.166 | 0.014 | 0.324 |
| Baseline (ISIC only) | NV | 2584 | 244 | 0.837 | 0.721 | 0.116 | 0.048 | 0.184 |
| Baseline (ISIC only) | SCC | 140 | 192 | 0.386 | 0.141 | 0.245 | 0.112 | 0.382 |
| Baseline (ISIC only) | BKL | 553 | 235 | 0.626 | 0.455 | 0.170 | 0.071 | 0.261 |
| Smartphone aug. | AK | 162 | 730 | 0.568 | 0.171 | 0.397 | 0.257 | 0.513 |
| Smartphone aug. | BCC | 689 | 845 | 0.705 | 0.343 | 0.362 | 0.296 | 0.429 |
| Smartphone aug. | MEL | 784 | 52 | 0.634 | 0.558 | 0.076 | -0.074 | 0.229 |
| Smartphone aug. | NV | 2584 | 244 | 0.860 | 0.652 | 0.208 | 0.143 | 0.278 |
| Smartphone aug. | SCC | 140 | 192 | 0.479 | 0.156 | 0.322 | 0.172 | 0.471 |
| Smartphone aug. | BKL | 553 | 235 | 0.575 | 0.477 | 0.098 | -0.002 | 0.200 |

## 2. Methods compared on the same PAD-UFES-20 images

2298 images from the held-out patients of fold(s) [0, 1, 2, 3, 4]. Fine-tuned and DANN models are evaluated out-of-fold; the source-only models never saw PAD-UFES-20. 'Gap recovered' = (BA_method - BA_baseline) / (BA_baseline,in-domain - BA_baseline,PAD). 'ISIC-test BA' shows what a model keeps on the source domain.

| method | seeds | balanced acc [95% CI] | macro-F1 [95% CI] | ΔBA vs baseline [95% CI] | ΔF1 vs baseline [95% CI] | gap recovered (%) | ISIC-test BA |
|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 1 | 0.346 [0.317, 0.377] | 0.235 [0.217, 0.254] | - | - | - | 0.622 |
| Smartphone aug. | 1 | 0.393 [0.362, 0.424] | 0.296 [0.275, 0.316] | 0.047 [0.010, 0.081] | 0.061 [0.041, 0.079] | 17.034 | 0.637 |
| Fine-tune (k=5) | 1 | 0.398 [0.366, 0.432] | 0.306 [0.283, 0.328] | 0.052 [0.013, 0.089] | 0.071 [0.050, 0.091] | 18.890 | 0.442 |
| Fine-tune (k=10) | 1 | 0.441 [0.412, 0.471] | 0.345 [0.322, 0.368] | 0.095 [0.059, 0.132] | 0.110 [0.088, 0.133] | 34.606 | 0.449 |
| Fine-tune (k=20) | 1 | 0.481 [0.450, 0.512] | 0.374 [0.351, 0.397] | 0.136 [0.099, 0.169] | 0.139 [0.115, 0.160] | 49.195 | 0.461 |
| Fine-tune (k=50) | 1 | 0.500 [0.469, 0.532] | 0.392 [0.367, 0.416] | 0.155 [0.117, 0.191] | 0.157 [0.133, 0.179] | 56.071 | 0.459 |
| Fine-tune (all) | 1 | 0.433 [0.404, 0.465] | 0.351 [0.328, 0.374] | 0.087 [0.052, 0.120] | 0.116 [0.095, 0.136] | 31.651 | 0.401 |
| Aug + fine-tune (k=5) | 1 | 0.453 [0.420, 0.484] | 0.352 [0.329, 0.376] | 0.107 [0.068, 0.144] | 0.116 [0.091, 0.141] | 38.763 | 0.458 |
| Aug + fine-tune (k=10) | 1 | 0.498 [0.465, 0.530] | 0.395 [0.368, 0.422] | 0.152 [0.116, 0.187] | 0.160 [0.134, 0.186] | 55.015 | 0.467 |
| Aug + fine-tune (k=20) | 1 | 0.512 [0.480, 0.543] | 0.423 [0.396, 0.449] | 0.166 [0.128, 0.204] | 0.188 [0.160, 0.215] | 60.142 | 0.469 |
| Aug + fine-tune (k=50) | 1 | 0.540 [0.510, 0.570] | 0.452 [0.426, 0.479] | 0.194 [0.156, 0.231] | 0.217 [0.191, 0.242] | 70.439 | 0.491 |
| Aug + fine-tune (all) | 1 | 0.520 [0.489, 0.552] | 0.435 [0.410, 0.461] | 0.174 [0.136, 0.209] | 0.200 [0.176, 0.224] | 63.064 | 0.447 |
| DANN | 1 | 0.314 [0.288, 0.341] | 0.195 [0.177, 0.214] | -0.032 [-0.063, -0.003] | -0.040 [-0.062, -0.019] | -11.606 | 0.591 |

### Per-class recall (PAD-UFES-20)

| method | AK | BCC | MEL | NV | SCC | BKL | macro (BA) |
|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 0.048 | 0.209 | 0.500 | 0.721 | 0.141 | 0.455 | 0.346 |
| Smartphone aug. | 0.171 | 0.343 | 0.558 | 0.652 | 0.156 | 0.477 | 0.393 |
| Fine-tune (k=5) | 0.193 | 0.396 | 0.423 | 0.795 | 0.260 | 0.319 | 0.398 |
| Fine-tune (k=10) | 0.275 | 0.404 | 0.538 | 0.746 | 0.344 | 0.340 | 0.441 |
| Fine-tune (k=20) | 0.325 | 0.394 | 0.673 | 0.738 | 0.359 | 0.400 | 0.481 |
| Fine-tune (k=50) | 0.338 | 0.430 | 0.692 | 0.787 | 0.339 | 0.417 | 0.500 |
| Fine-tune (all) | 0.271 | 0.497 | 0.423 | 0.820 | 0.188 | 0.400 | 0.433 |
| Aug + fine-tune (k=5) | 0.263 | 0.464 | 0.615 | 0.754 | 0.318 | 0.302 | 0.453 |
| Aug + fine-tune (k=10) | 0.308 | 0.495 | 0.712 | 0.746 | 0.380 | 0.345 | 0.498 |
| Aug + fine-tune (k=20) | 0.342 | 0.537 | 0.692 | 0.738 | 0.365 | 0.396 | 0.512 |
| Aug + fine-tune (k=50) | 0.399 | 0.555 | 0.731 | 0.730 | 0.401 | 0.426 | 0.540 |
| Aug + fine-tune (all) | 0.347 | 0.639 | 0.615 | 0.758 | 0.266 | 0.494 | 0.520 |
| DANN | 0.064 | 0.304 | 0.385 | 0.930 | 0.042 | 0.157 | 0.314 |

## Figures

- `fig_class_distribution.png`
- `fig_confusion_baseline.png`
- `fig_confusion_best_method.png`
- `fig_domain_gap_baseline.png`
- `fig_domain_gap_smartphone_aug.png`
- `fig_finetune_curve.png`
- `fig_methods.png`
- `fig_per_class_recall.png`
- `fig_training_curves.png`

## Notes

- The in-domain (ISIC test) and cross-domain (PAD-UFES-20) numbers are measured on different image sets with different class mixes, so the gap combines appearance shift, prior shift (see `fig_class_distribution.png`) and the different difficulty of the test sets.
- PAD-UFES-20 has few melanomas; per-class recall of MEL has wide confidence intervals.
- No lesion masks are available, so Grad-CAM results (see `gradcam/`) are descriptive, not a localisation score.