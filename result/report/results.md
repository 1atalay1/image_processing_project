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

The baseline reaches a balanced accuracy of **0.611** on the held-out ISIC 2019 test split (n=4912) but only **0.337** on PAD-UFES-20 smartphone images (n=2298): a drop of 0.274 (44.8% of the in-domain value). Macro-F1 falls from 0.607 to 0.236. 95% patient/lesion-level bootstrap CIs are in the table.

| model | metric | in_domain | in_lo | in_hi | cross_domain | cross_lo | cross_hi | gap_abs | gap_lo | gap_hi | gap_rel_pct | in_sd | cross_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | Balanced accuracy | 0.611 | 0.583 | 0.639 | 0.337 | 0.315 | 0.363 | 0.274 | 0.237 | 0.308 | 44.818 | 0.013 | 0.004 |
| Baseline (ISIC only) | Macro-F1 | 0.607 | 0.577 | 0.633 | 0.236 | 0.220 | 0.250 | 0.371 | 0.338 | 0.400 | 61.173 | 0.012 | 0.022 |
| Baseline (ISIC only) | Accuracy | 0.749 | 0.732 | 0.766 | 0.243 | 0.226 | 0.259 | 0.507 | 0.481 | 0.531 | 67.639 | 0.014 | 0.014 |
| Smartphone aug. | Balanced accuracy | 0.608 | 0.576 | 0.637 | 0.397 | 0.374 | 0.423 | 0.211 | 0.172 | 0.249 | 34.688 | 0.019 | 0.045 |
| Smartphone aug. | Macro-F1 | 0.593 | 0.564 | 0.619 | 0.316 | 0.300 | 0.332 | 0.277 | 0.242 | 0.309 | 46.706 | 0.017 | 0.041 |
| Smartphone aug. | Accuracy | 0.739 | 0.719 | 0.756 | 0.363 | 0.345 | 0.381 | 0.376 | 0.348 | 0.402 | 50.836 | 0.007 | 0.056 |

### Per-class recall

| model | class | n_in_domain | n_cross_domain | recall_in_domain | recall_cross_domain | drop | drop_lo | drop_hi |
|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | AK | 162 | 730 | 0.426 | 0.071 | 0.355 | 0.256 | 0.445 |
| Baseline (ISIC only) | BCC | 689 | 845 | 0.781 | 0.225 | 0.556 | 0.500 | 0.612 |
| Baseline (ISIC only) | MEL | 784 | 52 | 0.671 | 0.506 | 0.165 | 0.024 | 0.287 |
| Baseline (ISIC only) | NV | 2584 | 244 | 0.838 | 0.713 | 0.125 | 0.077 | 0.178 |
| Baseline (ISIC only) | SCC | 140 | 192 | 0.350 | 0.106 | 0.244 | 0.136 | 0.356 |
| Baseline (ISIC only) | BKL | 553 | 235 | 0.602 | 0.403 | 0.199 | 0.118 | 0.279 |
| Smartphone aug. | AK | 162 | 730 | 0.467 | 0.200 | 0.267 | 0.156 | 0.364 |
| Smartphone aug. | BCC | 689 | 845 | 0.808 | 0.405 | 0.403 | 0.348 | 0.454 |
| Smartphone aug. | MEL | 784 | 52 | 0.605 | 0.391 | 0.214 | 0.086 | 0.336 |
| Smartphone aug. | NV | 2584 | 244 | 0.836 | 0.626 | 0.210 | 0.148 | 0.271 |
| Smartphone aug. | SCC | 140 | 192 | 0.369 | 0.125 | 0.244 | 0.122 | 0.367 |
| Smartphone aug. | BKL | 553 | 235 | 0.565 | 0.637 | -0.072 | -0.158 | 0.015 |

## 2. Methods compared on the same PAD-UFES-20 images

2298 images from the held-out patients of fold(s) [0, 1, 2, 3, 4]. Fine-tuned and DANN models are evaluated out-of-fold; the source-only models never saw PAD-UFES-20. 'Gap recovered' = (BA_method - BA_baseline) / (BA_baseline,in-domain - BA_baseline,PAD). 'ISIC-test BA' shows what a model keeps on the source domain.

| method | seeds | balanced acc [95% CI] | macro-F1 [95% CI] | ΔBA vs baseline [95% CI] | ΔF1 vs baseline [95% CI] | gap recovered (%) | ISIC-test BA | BA SD over seeds | F1 SD over seeds |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 3 | 0.337 [0.315, 0.363] | 0.236 [0.220, 0.250] | - | - | - | 0.611 | 0.004 | 0.022 |
| Smartphone aug. | 3 | 0.397 [0.374, 0.423] | 0.316 [0.300, 0.332] | 0.060 [0.037, 0.080] | 0.081 [0.067, 0.093] | 21.862 | 0.608 | 0.045 | 0.041 |
| Fine-tune (k=5) | 3 | 0.423 [0.401, 0.446] | 0.327 [0.308, 0.344] | 0.086 [0.060, 0.108] | 0.091 [0.075, 0.107] | 31.254 | 0.442 | 0.034 | 0.027 |
| Fine-tune (k=10) | 3 | 0.465 [0.441, 0.490] | 0.363 [0.343, 0.383] | 0.128 [0.103, 0.152] | 0.128 [0.109, 0.143] | 46.600 | 0.446 | 0.018 | 0.020 |
| Fine-tune (k=20) | 3 | 0.485 [0.460, 0.511] | 0.390 [0.368, 0.410] | 0.147 [0.122, 0.173] | 0.154 [0.135, 0.170] | 53.717 | 0.456 | 0.017 | 0.022 |
| Fine-tune (k=50) | 3 | 0.504 [0.478, 0.530] | 0.409 [0.386, 0.430] | 0.167 [0.141, 0.193] | 0.173 [0.155, 0.191] | 60.814 | 0.454 | 0.022 | 0.028 |
| Fine-tune (all) | 3 | 0.582 [0.554, 0.611] | 0.576 [0.549, 0.600] | 0.245 [0.212, 0.273] | 0.340 [0.315, 0.364] | 89.364 | 0.460 | 0.007 | 0.003 |
| Aug + fine-tune (k=5) | 3 | 0.487 [0.464, 0.511] | 0.394 [0.372, 0.415] | 0.150 [0.120, 0.178] | 0.158 [0.137, 0.178] | 54.759 | 0.462 | 0.021 | 0.021 |
| Aug + fine-tune (k=10) | 3 | 0.515 [0.491, 0.539] | 0.424 [0.401, 0.444] | 0.178 [0.148, 0.206] | 0.188 [0.166, 0.207] | 64.797 | 0.473 | 0.008 | 0.014 |
| Aug + fine-tune (k=20) | 3 | 0.536 [0.513, 0.562] | 0.456 [0.432, 0.478] | 0.199 [0.171, 0.228] | 0.220 [0.197, 0.240] | 72.611 | 0.477 | 0.002 | 0.008 |
| Aug + fine-tune (k=50) | 3 | 0.561 [0.536, 0.589] | 0.485 [0.460, 0.509] | 0.223 [0.192, 0.254] | 0.250 [0.225, 0.272] | 81.514 | 0.487 | 0.004 | 0.009 |
| Aug + fine-tune (all) | 3 | 0.608 [0.582, 0.636] | 0.606 [0.579, 0.631] | 0.271 [0.233, 0.304] | 0.370 [0.342, 0.397] | 98.929 | 0.504 | 0.008 | 0.001 |
| DANN | 3 | 0.306 [0.284, 0.328] | 0.202 [0.186, 0.217] | -0.032 [-0.053, -0.013] | -0.034 [-0.048, -0.020] | -11.624 | 0.597 | 0.002 | 0.009 |
| DANN (λ = 0.1) | 1 | 0.349 [0.321, 0.374] | 0.261 [0.242, 0.280] | 0.006 [-0.023, 0.034] | 0.025 [0.005, 0.046] | 2.364 | 0.599 | - | - |

### Per-class recall (PAD-UFES-20)

| method | AK | BCC | MEL | NV | SCC | BKL | macro (BA) |
|---|---|---|---|---|---|---|---|
| Baseline (ISIC only) | 0.071 | 0.225 | 0.506 | 0.713 | 0.106 | 0.403 | 0.337 |
| Smartphone aug. | 0.200 | 0.405 | 0.391 | 0.626 | 0.125 | 0.637 | 0.397 |
| Fine-tune (k=5) | 0.263 | 0.400 | 0.558 | 0.736 | 0.266 | 0.316 | 0.423 |
| Fine-tune (k=10) | 0.314 | 0.433 | 0.660 | 0.714 | 0.330 | 0.339 | 0.465 |
| Fine-tune (k=20) | 0.370 | 0.445 | 0.647 | 0.720 | 0.349 | 0.376 | 0.485 |
| Fine-tune (k=50) | 0.377 | 0.483 | 0.660 | 0.786 | 0.321 | 0.397 | 0.504 |
| Fine-tune (all) | 0.728 | 0.707 | 0.526 | 0.695 | 0.260 | 0.577 | 0.582 |
| Aug + fine-tune (k=5) | 0.363 | 0.512 | 0.705 | 0.701 | 0.285 | 0.359 | 0.487 |
| Aug + fine-tune (k=10) | 0.395 | 0.537 | 0.724 | 0.680 | 0.351 | 0.403 | 0.515 |
| Aug + fine-tune (k=20) | 0.426 | 0.595 | 0.712 | 0.708 | 0.340 | 0.437 | 0.536 |
| Aug + fine-tune (k=50) | 0.454 | 0.622 | 0.731 | 0.730 | 0.340 | 0.488 | 0.561 |
| Aug + fine-tune (all) | 0.742 | 0.770 | 0.603 | 0.713 | 0.208 | 0.616 | 0.608 |
| DANN | 0.063 | 0.310 | 0.288 | 0.923 | 0.054 | 0.194 | 0.306 |
| DANN (λ = 0.1) | 0.125 | 0.441 | 0.365 | 0.844 | 0.083 | 0.234 | 0.349 |

### Paired comparisons between methods

Same patient resamples for A and B; the intervals are not adjusted for multiple comparisons.

| A | B | ΔBA (A − B) [95% CI] | ΔF1 (A − B) [95% CI] |
|---|---|---|---|
| Fine-tune (k=5) | Smartphone aug. | 0.026 [0.000, 0.052] | 0.011 [-0.006, 0.028] |
| Fine-tune (k=10) | Smartphone aug. | 0.068 [0.043, 0.095] | 0.047 [0.029, 0.064] |
| Fine-tune (k=20) | Smartphone aug. | 0.087 [0.061, 0.114] | 0.073 [0.056, 0.091] |
| Fine-tune (k=50) | Smartphone aug. | 0.107 [0.081, 0.133] | 0.093 [0.075, 0.111] |
| Fine-tune (all) | Smartphone aug. | 0.185 [0.157, 0.213] | 0.260 [0.236, 0.283] |
| Aug + fine-tune (k=5) | Fine-tune (k=5) | 0.064 [0.041, 0.084] | 0.067 [0.052, 0.082] |
| Aug + fine-tune (k=5) | Smartphone aug. | 0.090 [0.064, 0.116] | 0.078 [0.061, 0.095] |
| Aug + fine-tune (k=10) | Fine-tune (k=10) | 0.050 [0.029, 0.067] | 0.061 [0.045, 0.074] |
| Aug + fine-tune (k=10) | Smartphone aug. | 0.118 [0.092, 0.141] | 0.108 [0.090, 0.125] |
| Aug + fine-tune (k=20) | Fine-tune (k=20) | 0.052 [0.032, 0.070] | 0.066 [0.050, 0.081] |
| Aug + fine-tune (k=20) | Smartphone aug. | 0.139 [0.115, 0.164] | 0.139 [0.122, 0.157] |
| Aug + fine-tune (k=50) | Fine-tune (k=50) | 0.057 [0.038, 0.075] | 0.076 [0.060, 0.091] |
| Aug + fine-tune (k=50) | Smartphone aug. | 0.163 [0.138, 0.189] | 0.169 [0.149, 0.188] |
| Aug + fine-tune (all) | Fine-tune (all) | 0.026 [0.006, 0.045] | 0.030 [0.011, 0.048] |
| Aug + fine-tune (all) | Smartphone aug. | 0.211 [0.180, 0.240] | 0.290 [0.264, 0.312] |
| DANN (λ = 0.1) | DANN | 0.041 [0.014, 0.065] | 0.048 [0.032, 0.064] |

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
- Training seed(s): [0, 1, 2]. The bootstrap intervals describe the uncertainty of the test images, not the variation between training runs.
- `all` fine-tunes on every labeled image of the training pool. It is a reference point, not an upper bound: the pool is class-imbalanced and the low-learning-rate, 10-epoch schedule was not tuned for it.
- No lesion masks are available, so Grad-CAM results (see `gradcam/`) are descriptive, not a localisation score.
- The written analysis of these tables, including Grad-CAM and feature space, is `REPORT.md` (`writeup.py`).