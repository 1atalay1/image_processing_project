# Live demonstration plan

Given after slide 15 (there is no demonstration slide), about 2.5 minutes. Mustafa Emir Ceran operates the phone, Osman Gazi Atalay explains
the stages and runs the same photo on the laptop. Rehearse it once with a clock.

## Before the day

1. **Install the app on a real phone** (64-bit ARM, Android 7.0 or newer): copy
   `release/skin-lesion-classifier-arm64-v8a.apk` to the phone and open it. So far the app has only been tested on an
   Android emulator, so try every step below on the phone well in advance.
2. Copy `ceng471/demo/lesion.jpg` and `ceng471/demo/healthy_skin.jpg` to the phone's gallery. Both are crops of
   PAD-UFES-20 pictures (CC BY 4.0) that were part of the app model's training data: they show how the system works,
   not how accurate it is. Say so if asked.
3. On the laptop, in the project folder, install the three packages and run the check once:

   ```powershell
   pip install numpy pillow onnxruntime
   ```

   ```powershell
   python scripts/predict_photo.py ceng471/demo/lesion.jpg --out stages.png
   ```

4. Check that the projector can show the phone screen (any screen-mirroring tool you already use, or a document
   camera). If not, plan to walk the phone to the instructor and use the laptop for the projector.
5. Open the files of the code tour below in an editor, in this order.

## Steps

| # | Who | Do | What appears | Say |
|---|---|---|---|---|
| 1 | Mustafa Emir Ceran | Open the app. | Start screen with the model card and the measured error rates. | Everything runs on the phone; the app has no Internet permission and checks at start that it reproduces the Python outputs. |
| 2 | Mustafa Emir Ceran | **Choose photo** → `lesion.jpg`. | Six scores, nevus (NV) close to 100%. | Osman Gazi Atalay: upright → centre square → anti-aliased resize → the gate accepts → the classifier → softmax. |
| 3 | Mustafa Emir Ceran | Switch on **Show where the model looked**. | Yellow-to-red overlay on the lesion. | It is the class activation map of the top class, not an outline of the lesion. |
| 4 | Mustafa Emir Ceran | **Choose photo** → `healthy_skin.jpg`. | "No skin lesion found in this photo". | The gate gave almost 0, below its threshold 0.5, so the classifier was not run. |
| 5 | Osman Gazi Atalay | Run the laptop command above, then the same with `healthy_skin.jpg`. Open `stages.png`. | Console: gate 1.0000 accepted, NV 100%; for healthy skin gate 0.0005, no lesion. Picture: photo, 256 square, 224 input, 7×7 map, heatmap. | The same two ONNX files and the same stages as on the phone, made visible one by one. |

Do not photograph classmates' skin: the model is wrong often, and a "melanoma" answer would be upsetting. If someone
asks for a live photo, photograph your own hand and expect the "no lesion" message.

## If something fails

* **Phone or mirroring:** use the laptop script (step 5) for both photos; the figure `ceng471/figures/fig_demo_stages.png` shows the expected picture.
* **Laptop Python:** show `ceng471/figures/fig_demo_stages.png` and the app screenshots `ceng471/figures/app_*.png`
  (Figure 10 of the report).
* Do not demonstrate on the Android emulator: one photo took tens of seconds there.

## Code tour: be ready to open any of these

| If asked about… | Open | Look at |
|---|---|---|
| resizing and aliasing | `mobile/lib/src/preprocess.dart` | `resizeBicubic`, `_bicubic`, `centreSquare` |
| label mapping, patient-level splits | `domainshift/labels.py`, `domainshift/prepare.py` | `group_folds`, `assign_isic_splits` |
| smartphone augmentation | `domainshift/augment.py` | `_smartphone_chain`, `_surround_mask` (morphological reconstruction), `jpeg_approx` (DCT) |
| the CNN and DANN | `domainshift/models.py`, `domainshift/engine.py` | `Classifier`, `grad_reverse`, `DomainDiscriminator`, `dann_lambda` |
| metrics and confidence intervals | `domainshift/metrics.py` | `confusion`, `metrics_from_cm`, `bootstrap_samples` |
| Grad-CAM | `domainshift/gradcam.py` | `grad_cam`, `cam_stats` |
| the lesion gate | `domainshift/gate.py`, `mobile/lib/src/gate.dart` | `GateNet`, `GateDecision` |
| from PyTorch to the phone | `domainshift/export.py`, `mobile/lib/src/classifier.dart` | export checks, `screen`, self-check |
| the order of decisions in the app | `mobile/lib/src/home_page.dart` | gate first; the classifier runs only if it accepts |
| the demo script | `scripts/predict_photo.py` | `prepare`, `stages` |

Both members must be able to answer questions on every row, whoever wrote the code.
