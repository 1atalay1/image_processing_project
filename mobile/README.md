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
* the preprocessing and inference times.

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
build_apk.ps1              build / analyze / test helper for Windows
test_driver/               driver for running the device tests with a prebuilt APK
tool/make_goldens.py       reference data for the preprocessing test
```
