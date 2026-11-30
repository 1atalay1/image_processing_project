# Results

## 0. Data and splits

### ISIC 2019 (source, dermoscopy)

24839 images in 13683 lesion groups. Groups present in more than one partition: **0**. 2084 images (8.4%) have no lesion_id and form single-image groups.

| class | train | val | test | total |
|---|---|---|---|---|
| AK | 621 | 84 | 162 | 867 |
| BCC | 2285 | 349 | 689 | 3323 |
| MEL | 3241 | 497 | 784 | 4522 |
| NV | 9004 | 1287 | 2584 | 12875 |
| SCC | 444 | 44 | 140 | 628 |
| BKL | 1847 | 224 | 553 | 2624 |
| total | 17442 | 2485 | 4912 | 24839 |

### PAD-UFES-20 (target, smartphone)

2298 images in 1373 patient groups. Groups present in more than one partition: **0**.

| class | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | total |
|---|---|---|---|---|---|---|
| AK | 144 | 135 | 127 | 170 | 154 | 730 |
| BCC | 173 | 171 | 175 | 134 | 192 | 845 |
| MEL | 13 | 9 | 5 | 14 | 11 | 52 |
| NV | 45 | 48 | 54 | 51 | 46 | 244 |
| SCC | 37 | 35 | 38 | 42 | 40 | 192 |
| BKL | 48 | 43 | 49 | 48 | 47 | 235 |
| total | 460 | 441 | 448 | 459 | 490 | 2298 |

## 1. Domain gap of the source-only models

The baseline reaches a balanced accuracy of **0.617** on the held-out ISIC 2019 test split (n=4912) but only **0.341** on PAD-UFES-20 smartphone images (n=2298): a drop of 0.275 (44.6% of the in-domain value). Macro-F1 falls from 0.608 to 0.232. 95% patient/lesion-level bootstrap CIs are in the table.

| model | metric | in_domain | in_lo | in_hi | cross_domain | cross_lo | cross_hi | gap_abs | gap_lo | gap_hi | gap_rel_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | Balanced accuracy | 0.617 | 0.586 | 0.650 | 0.341 | 0.312 | 0.372 | 0.275 | 0.232 | 0.315 | 44.648 |
| Baseline (ISIC only) | Macro-F1 | 0.608 | 0.578 | 0.637 | 0.232 | 0.213 | 0.251 | 0.376 | 0.339 | 0.408 | 61.803 |
| Baseline (ISIC only) | Accuracy | 0.747 | 0.728 | 0.766 | 0.240 | 0.222 | 0.259 | 0.507 | 0.479 | 0.533 | 67.841 |
| Smartphone aug. | Balanced accuracy | 0.620 | 0.586 | 0.655 | 0.422 | 0.391 | 0.456 | 0.198 | 0.150 | 0.241 | 31.868 |
| Smartphone aug. | Macro-F1 | 0.613 | 0.580 | 0.643 | 0.312 | 0.292 | 0.332 | 0.301 | 0.264 | 0.338 | 49.129 |
| Smartphone aug. | Accuracy | 0.764 | 0.744 | 0.780 | 0.346 | 0.325 | 0.366 | 0.418 | 0.389 | 0.447 | 54.697 |

### Per-class recall

| model | class | n_in_domain | n_cross_domain | recall_in_domain | recall_cross_domain | drop | drop_lo | drop_hi |
|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | AK | 162 | 730 | 0.444 | 0.049 | 0.395 | 0.295 | 0.496 |
| Baseline (ISIC only) | BCC | 689 | 845 | 0.763 | 0.218 | 0.546 | 0.483 | 0.607 |
| Baseline (ISIC only) | MEL | 784 | 52 | 0.662 | 0.481 | 0.181 | 0.026 | 0.326 |
| Baseline (ISIC only) | NV | 2584 | 244 | 0.834 | 0.721 | 0.113 | 0.048 | 0.177 |
| Baseline (ISIC only) | SCC | 140 | 192 | 0.371 | 0.115 | 0.257 | 0.128 | 0.398 |
| Baseline (ISIC only) | BKL | 553 | 235 | 0.624 | 0.464 | 0.160 | 0.062 | 0.255 |
| Smartphone aug. | AK | 162 | 730 | 0.481 | 0.175 | 0.306 | 0.181 | 0.434 |
| Smartphone aug. | BCC | 689 | 845 | 0.803 | 0.368 | 0.435 | 0.373 | 0.493 |
| Smartphone aug. | MEL | 784 | 52 | 0.645 | 0.615 | 0.030 | -0.127 | 0.197 |
| Smartphone aug. | NV | 2584 | 244 | 0.870 | 0.721 | 0.148 | 0.089 | 0.211 |
| Smartphone aug. | SCC | 140 | 192 | 0.343 | 0.130 | 0.213 | 0.086 | 0.359 |
| Smartphone aug. | BKL | 553 | 235 | 0.577 | 0.523 | 0.053 | -0.041 | 0.149 |

## 2. Methods compared on the same PAD-UFES-20 images

2298 images from the held-out patients of fold(s) [0, 1, 2, 3, 4]. Fine-tuned and DANN models are evaluated out-of-fold; the source-only models never saw PAD-UFES-20. 'Gap recovered' = (BA_method - BA_baseline) / (BA_baseline,in-domain - BA_baseline,PAD). 'ISIC-test BA' shows what a model keeps on the source domain.

| method | seeds | balanced acc [95% CI] | macro-F1 [95% CI] | ΔBA vs baseline [95% CI] | ΔF1 vs baseline [95% CI] | gap recovered (%) | ISIC-test BA |
|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 1 | 0.341 [0.312, 0.372] | 0.232 [0.213, 0.251] | - | - | - | 0.617 |
| Smartphone aug. | 1 | 0.422 [0.391, 0.456] | 0.312 [0.292, 0.332] | 0.081 [0.047, 0.113] | 0.080 [0.061, 0.099] | 29.435 | 0.620 |
| Fine-tune (k=5) | 1 | 0.398 [0.369, 0.429] | 0.307 [0.286, 0.329] | 0.057 [0.020, 0.095] | 0.074 [0.054, 0.095] | 20.630 | 0.445 |
| Fine-tune (k=10) | 1 | 0.454 [0.421, 0.485] | 0.349 [0.325, 0.373] | 0.112 [0.070, 0.150] | 0.117 [0.093, 0.139] | 40.820 | 0.452 |
| Fine-tune (k=20) | 1 | 0.476 [0.443, 0.508] | 0.375 [0.351, 0.397] | 0.135 [0.097, 0.168] | 0.142 [0.117, 0.164] | 48.868 | 0.464 |
| Fine-tune (k=50) | 1 | 0.499 [0.467, 0.531] | 0.396 [0.370, 0.421] | 0.158 [0.117, 0.196] | 0.163 [0.138, 0.187] | 57.362 | 0.461 |
| Fine-tune (all) | 1 | 0.597 [0.568, 0.628] | 0.583 [0.555, 0.612] | 0.255 [0.212, 0.295] | 0.351 [0.321, 0.379] | 92.803 | 0.457 |
| Aug + fine-tune (k=5) | 1 | 0.432 [0.401, 0.465] | 0.340 [0.317, 0.362] | 0.091 [0.053, 0.129] | 0.107 [0.083, 0.131] | 33.096 | 0.457 |
| Aug + fine-tune (k=10) | 1 | 0.465 [0.434, 0.497] | 0.381 [0.356, 0.404] | 0.124 [0.084, 0.163] | 0.148 [0.122, 0.175] | 45.024 | 0.471 |
| Aug + fine-tune (k=20) | 1 | 0.510 [0.478, 0.541] | 0.426 [0.399, 0.452] | 0.169 [0.130, 0.203] | 0.193 [0.166, 0.218] | 61.337 | 0.478 |
| Aug + fine-tune (k=50) | 1 | 0.537 [0.504, 0.568] | 0.451 [0.424, 0.477] | 0.196 [0.154, 0.234] | 0.219 [0.190, 0.245] | 71.072 | 0.501 |
| Aug + fine-tune (all) | 1 | 0.603 [0.573, 0.634] | 0.602 [0.569, 0.630] | 0.262 [0.221, 0.303] | 0.369 [0.336, 0.401] | 95.251 | 0.503 |
| DANN | 1 | 0.295 [0.272, 0.322] | 0.200 [0.182, 0.218] | -0.046 [-0.077, -0.018] | -0.032 [-0.053, -0.011] | -16.694 | 0.602 |

### Per-class recall (PAD-UFES-20)

| method | AK | BCC | MEL | NV | SCC | BKL | macro (BA) |
|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 0.049 | 0.218 | 0.481 | 0.721 | 0.115 | 0.464 | 0.341 |
| Smartphone aug. | 0.175 | 0.368 | 0.615 | 0.721 | 0.130 | 0.523 | 0.422 |
| Fine-tune (k=5) | 0.205 | 0.413 | 0.423 | 0.820 | 0.229 | 0.298 | 0.398 |
| Fine-tune (k=10) | 0.251 | 0.427 | 0.596 | 0.779 | 0.307 | 0.362 | 0.454 |
| Fine-tune (k=20) | 0.316 | 0.422 | 0.635 | 0.758 | 0.323 | 0.400 | 0.476 |
| Fine-tune (k=50) | 0.368 | 0.446 | 0.692 | 0.799 | 0.276 | 0.413 | 0.499 |
| Fine-tune (all) | 0.734 | 0.679 | 0.558 | 0.713 | 0.292 | 0.604 | 0.597 |
| Aug + fine-tune (k=5) | 0.236 | 0.475 | 0.519 | 0.783 | 0.297 | 0.285 | 0.432 |
| Aug + fine-tune (k=10) | 0.299 | 0.488 | 0.500 | 0.754 | 0.359 | 0.391 | 0.465 |
| Aug + fine-tune (k=20) | 0.347 | 0.546 | 0.596 | 0.762 | 0.380 | 0.430 | 0.510 |
| Aug + fine-tune (k=50) | 0.397 | 0.556 | 0.712 | 0.770 | 0.365 | 0.421 | 0.537 |
| Aug + fine-tune (all) | 0.752 | 0.728 | 0.577 | 0.717 | 0.255 | 0.591 | 0.603 |
| DANN | 0.074 | 0.329 | 0.231 | 0.926 | 0.042 | 0.170 | 0.295 |

### Paired comparisons between methods

Same patient resamples for A and B; the intervals are not adjusted for multiple comparisons.

| A | B | ΔBA (A − B) [95% CI] | ΔF1 (A − B) [95% CI] |
|---|---|---|---|
| Fine-tune (k=5) | Smartphone aug. | -0.024 [-0.063, 0.020] | -0.005 [-0.026, 0.019] |
| Fine-tune (k=10) | Smartphone aug. | 0.031 [-0.010, 0.073] | 0.037 [0.014, 0.062] |
| Fine-tune (k=20) | Smartphone aug. | 0.053 [0.016, 0.090] | 0.063 [0.038, 0.086] |
| Fine-tune (k=50) | Smartphone aug. | 0.077 [0.039, 0.114] | 0.084 [0.061, 0.108] |
| Fine-tune (all) | Smartphone aug. | 0.174 [0.139, 0.213] | 0.271 [0.244, 0.300] |
| Aug + fine-tune (k=5) | Fine-tune (k=5) | 0.034 [-0.002, 0.068] | 0.033 [0.012, 0.053] |
| Aug + fine-tune (k=5) | Smartphone aug. | 0.010 [-0.027, 0.045] | 0.028 [0.007, 0.049] |
| Aug + fine-tune (k=10) | Fine-tune (k=10) | 0.012 [-0.021, 0.044] | 0.031 [0.009, 0.053] |
| Aug + fine-tune (k=10) | Smartphone aug. | 0.043 [0.010, 0.077] | 0.069 [0.048, 0.091] |
| Aug + fine-tune (k=20) | Fine-tune (k=20) | 0.034 [0.001, 0.066] | 0.051 [0.027, 0.072] |
| Aug + fine-tune (k=20) | Smartphone aug. | 0.088 [0.055, 0.119] | 0.114 [0.091, 0.138] |
| Aug + fine-tune (k=50) | Fine-tune (k=50) | 0.038 [0.006, 0.068] | 0.055 [0.032, 0.078] |
| Aug + fine-tune (k=50) | Smartphone aug. | 0.115 [0.085, 0.145] | 0.139 [0.116, 0.163] |
| Aug + fine-tune (all) | Fine-tune (all) | 0.007 [-0.024, 0.040] | 0.019 [-0.010, 0.048] |
| Aug + fine-tune (all) | Smartphone aug. | 0.181 [0.147, 0.216] | 0.290 [0.260, 0.317] |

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
- Training seed(s): [0]. The bootstrap intervals describe the uncertainty of the test images, not the variation between training runs.
- `all` fine-tunes on every labeled image of the training pool. It is a reference point, not an upper bound: the pool is class-imbalanced and the low-learning-rate, 10-epoch schedule was not tuned for it.
- No lesion masks are available, so Grad-CAM results (see `gradcam/`) are descriptive, not a localisation score.
- The written analysis of these tables, including Grad-CAM and feature space, is `REPORT.md` (`writeup.py`).