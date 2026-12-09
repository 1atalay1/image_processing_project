# Skin Lesion Classifier (Android app)

A small app to **try the trained model on a phone**: take or choose a photo and see the model's output. The model runs
on the device with [ONNX Runtime](https://onnxruntime.ai); the photo never leaves the phone and the app needs no
internet connection and no permissions.

> **Research prototype, not a medical device.** On smartphone photos the models of this project are wrong often. The
> app must never be used to diagnose skin cancer or to rule it out.

## What it shows

* a warning that this is not a medical device, and a **model card**: training recipe, cross-validated balanced accuracy
  on PAD-UFES-20 and the share of melanomas the recipe **missed** there;
* an **on-device self-check**: at start the app runs a test input stored with the model and compares the outputs with
  those computed in Python for exactly that file;
* for a photo: the **score of each of the six classes**, the class with the highest score, and a **class activation
  map** showing which regions raised that score (for this network it equals Grad-CAM);
* the preprocessing and inference times;
* **"No skin lesion found in this photo"** (and no result) when the [lesion gate](#lesion-gate-first-check) rejects the
  photo. In builds without a gate, the energy-score check below shows "Invalid image: not a skin lesion photo", and
  the output can still be shown on request, marked as meaningless.

## Lesion gate (first check)

A second, small network (MobileNetV3-Small) answers one question before the classifier runs: *is this a close-up of a
skin lesion?* Only accepted photos are classified. It is trained to reject everyday objects, whole hands and faces and
close-ups of healthy skin (`domainshift/gate.py` lists the data). The bundled gate on its test photos:

| photos | result |
|---|---|
| lesion photos (PAD-UFES-20, MILK10k), 2 580 | 100% accepted |
| healthy skin: hands, faces, skin patches, 2 955 | 99.6% rejected |
| everyday photos (COCO), 960 | 99.9% rejected |
| picture kinds never used in training (Imagenette, flowers), 7 595 | 95.8% rejected |

The test photos come from the same few collections as the training photos, and no independent set of phone photos of
healthy skin was available, so try it with your own photos. Things that resemble lesions can pass, and other skin
conditions are likely to pass and then get one of the six classes. Details: [docs/REPORT.md](../docs/REPORT.md),
section 7.1. The rates are also stored in `gate_info.json` and shown on the model card.

To train it again, upload `colab_gate.ipynb` (repository root) to Google Colab, select a GPU runtime and run all cells
(about 30 minutes). Unzip the downloaded `gate_model.zip` into `mobile/assets/model/` (`gate.onnx`, `gate_info.json`,
`gate_parity.json`) and rebuild the app. The self-check also checks the gate.

## Rejecting photos that are not skin lesions (fallback without a gate)

A softmax classifier always shares 100% among its six classes, so a photo of a cup can get a 90% "top class". Without
retraining, the app computes the **energy score** of the model's logits, `score = T · logsumexp(logits / T)` with
`T = 1` (Liu et al., NeurIPS 2020), and accepts a photo only if `score ≥ threshold`. The threshold is stored in the
`"ood"` block of `assets/model/model_info.json`, together with the SHA-256 of the model file it belongs to; the
self-check fails if they do not match. A model without an `"ood"` block shows every result, as before.

The threshold was chosen so that 95% of real lesion photos are accepted (`python -m domainshift.ood calibrate`). The
PAD-UFES-20 photos are not available outside Colab and the app's model was trained on all of them, so the calibration
used **MILK10k clinical close-up lesion photos** from the ISIC archive (5 240 photos, never seen in training), half to
choose the threshold and half to check it:

| photos | n | energy (threshold 2.17) | max softmax (threshold 0.38) |
|---|---|---|---|
| MILK10k lesions, held out | 2 620 | 94.8% accepted | 95.0% accepted |
| Imagenette (dogs, fish, trucks, churches, …) | 3 925 | 36% rejected | 29% rejected |
| flower photos | 3 670 | 26% rejected | 23% rejected |
| AUROC lesions vs. unrelated | | 0.75 | 0.66 |

Energy separates better than the max softmax, but on its own it **rejects only about a third of unrelated photos**:
MILK10k photos are themselves unlike the training photos, so the model's logits on them are as small as on many
unrelated photos. To recalibrate on photos closer to the app's use (e.g. a held-out PAD-UFES-20 split on Colab):

```powershell
python -m domainshift.ood calibrate --model_dir mobile/assets/model --id <lesion photo folder> --ood <unrelated photo folders> --write
```

A model exported with an older version of `domainshift/export.py` has no `logits` output; add it without touching the
weights with `python -m domainshift.ood add-logits --model_dir mobile/assets/model` (done for the bundled model).

## 1. Put the model into the app

Run section 7 of `colab_pipeline.ipynb` and download `mobile_model.zip`. Unzip its three files into
`mobile/assets/model/`:

```
mobile/assets/model/skin_lesion.onnx   (about 16 MB for EfficientNet-B0)
mobile/assets/model/model_info.json
mobile/assets/model/parity.json
```

To try the app before the trained model exists, create an **untrained placeholder** (the app labels it clearly; its
outputs are meaningless). Run this in the repository root; it needs the Python packages of `requirements.txt`:

```powershell
python -m domainshift.export --placeholder --out_dir mobile/assets/model
```

This repository includes the final model. Git ignores these files by default, so add a new export with
`git add -f mobile/assets/model/*`.

## 2. Build and install

A ready-built APK for 64-bit ARM phones (nearly all current Android phones) is in [`release/`](../release/): copy it
to the phone and open it. To build the app yourself:

Requirements: Flutter 3.44 or newer and the Android SDK (Android Studio). Check with `flutter doctor`.

On Windows, Dart's analyzer and compiler fail when the folder path contains non-ASCII characters (for example Turkish
letters). Use the script in this folder: it copies the app to `%LOCALAPPDATA%\skin_lesion_app_build`, builds there and
copies the APK back to `mobile\dist\`.

```powershell
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1
```

Add `-SplitPerAbi` for smaller, per-processor APKs (`arm64-v8a` for current phones). If your project path has only
ASCII characters, plain `flutter build apk --release` inside `mobile/` works too.

Install: copy `mobile\dist\skin-lesion-classifier-release.apk` to the phone and open it (allow installing apps from
this source), or connect the phone with USB debugging and run:

```powershell
adb install -r .\mobile\dist\skin-lesion-classifier-release.apk
```

(`adb` is in `%LOCALAPPDATA%\Android\Sdk\platform-tools`.) The release APK is signed with Android's debug key, which is
fine for testing and demos but not for publishing in a store.

## 3. Tests

```powershell
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command analyze
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command test
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command integration -Device emulator-5554
```

With little free memory (an emulator and a Gradle build at the same time can crash), build the test APK with the
emulator closed, then start the emulator and run the same device tests with it:

```powershell
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command itest-apk
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command itest-run -Device emulator-5554
```

| Test | What it checks |
|---|---|
| `test/preprocess_test.dart` | the photo preprocessing gives **exactly** the pixels of the training code (`prepare.py`), including odd sizes and EXIF rotation |
| `test/widget_test.dart` | the screen: warning, model card, scores sorted, heatmap switch, error handling (with a fake model) |
| `integration_test/app_test.dart` | on a device or emulator: the bundled model reproduces the Python outputs and a photo is analysed |

The reference images for the preprocessing test are produced by the training code with
`python mobile/tool/make_goldens.py` (use Pillow 11 or 12).

## 4. How the app repeats the training pipeline

1. The photo is decoded with its EXIF orientation applied. Large photos are first limited to 2048 px by Android.
2. The centre square is resized to 256 × 256 with a Dart port of Pillow's antialiased bicubic filter
   (`lib/src/preprocess.dart`), bit-exact with Pillow 11/12. A naive resize would change the model's input.
3. The ONNX graph itself resizes to 224 px and normalizes, exactly like the evaluation code. `export.py` refuses a
   model whose ONNX Runtime outputs differ from PyTorch.
4. The model file is copied to app storage under a name that contains its SHA-256, so an updated app can never run a
   stale model.

## Code

```
lib/main.dart              app and theme
lib/src/home_page.dart     screen
lib/src/classifier.dart    ONNX Runtime session, self-check
lib/src/preprocess.dart    Pillow-compatible preprocessing
lib/src/heatmap.dart       class activation map overlay
lib/src/model_info.dart    model_info.json and parity.json
lib/src/gate.dart          lesion gate: is this a skin lesion photo? (runs before the classifier)
lib/src/ood.dart           energy score and threshold, the fallback without a gate
build_apk.ps1              build / analyze / test helper for Windows
test_driver/               driver for running the device tests with a prebuilt APK
tool/make_goldens.py       reference data for the preprocessing test
```
