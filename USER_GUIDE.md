# User guide: Google Colab and the Android app

All training runs on Google Colab's GPU. You only run the notebook cells in order. The Android app is built on your
computer.

## A. Running again after a code change

Your Drive keeps the data cache and the finished runs in `MyDrive/skin_domain_shift/`. Nothing has to be deleted.

1. **Replace the code package:** build it with `python scripts/make_zip.py` (it writes `skin-domain-shift.zip` into the
   project folder), rename the old `skin-domain-shift.zip` on Drive (Drive would otherwise keep two files with the
   same name), then upload the new one. The notebook stops with an error if it finds old code.
2. In Colab: `File → Upload notebook` → the new `colab_pipeline.ipynb`. Then `Runtime → Change runtime type → T4 GPU`.
3. Run the cells in order. Before section 5, the **plan cell** shows which runs will be skipped and which will be
   trained. Runs made with an older recipe move to `runs/_superseded/`. Once all three seeds have run it reads
   `171 up to date`; if it unexpectedly offers to train runs that should exist, check the `runs/` folder on Drive first.
4. Section 5e adds the DANN run with λ = 0.1 on seed 0 (about 1.3 hours; set `RUN_LAMBDA_SENSITIVITY = False` to
   skip it). A free Colab session can end before all of this is done: run the same cells again in a new session.
5. Section 6 makes the tables, figures, Grad-CAM and `REPORT.md`.
6. Section 7 trains the app model and downloads **`mobile_model.zip`**.
7. Section 8 downloads **`results.zip`**.
8. On your computer:
   * keep a copy of the old `result/` folder if you want to compare, then unzip `results.zip` into an empty `result/`;
   * `result/gradcam/observations.md` contains notes on the figures of one particular run: copy it over only if you have
     checked that it still matches the new figures;
   * regenerate the report: `python -m domainshift.writeup --runs_dir result --out docs/REPORT.md` (needs only numpy,
     pandas and matplotlib), or copy `result/report/REPORT.md`;
   * unzip `mobile_model.zip` into `mobile/assets/model/` and build the app (part D).

## B. First-time setup (new Drive or new computer)

1. Build the code package with `python scripts/make_zip.py`, create the folder `MyDrive/skin_domain_shift/` and
   upload `skin-domain-shift.zip` into it.
2. Open `colab_pipeline.ipynb` in Colab and select a T4 GPU.
3. Datasets (`DATA_SOURCE` in section 2):
   * `"kaggle"` (default) downloads them directly. If Kaggle asks you to sign in: kaggle.com → *Settings → API →
     Create New Token*, then add `KAGGLE_USERNAME` and `KAGGLE_KEY` under 🔑 **Secrets** in Colab ("Notebook access").
   * `"drive"`: put the two dataset zips in `MyDrive/skin_domain_shift/data/isic.zip` and `.../pad.zip`.
4. Run the cells. A first complete run with three seeds and the λ check takes about 8 hours of T4 time (one seed:
   about 2 hours). If the session disconnects, run the same cells again: finished runs are skipped and a running one
   resumes from its last epoch.

## C. Reading the results

| File | Content |
|---|---|
| `report/REPORT.md` | the written report: methods, results, Grad-CAM, discussion, limitations |
| `report/results.md` | all tables, including the data and split summary |
| `report/table_domain_gap.csv` | domain gap: ISIC test vs PAD-UFES-20 with 95% CIs |
| `report/table_methods.csv` | all methods on the same PAD images, paired CIs, % of the gap recovered, ISIC retention |
| `report/table_pairwise.csv` | paired differences between methods (augmentation start; fine-tuning vs augmentation; the λ check vs DANN) |
| `report/table_per_seed.csv` | every method's PAD metrics for each training seed (only with several seeds) |
| `report/fig_*.png` | figures (`fig_finetune_curve`, `fig_methods`, `fig_per_class_recall`, …) |
| `gradcam/`, `features/` | Grad-CAM examples and statistics, t-SNE and proxy A-distance |

`REPORT.md` states what the numbers show. Where it suggests a cause (for example for DANN), it says that the
explanation was not tested separately; keep that wording in your submission.

## D. Android app

A ready-built APK for most Android phones (64-bit ARM) is in `release/`: copy it to the phone and open it.

To build it yourself, see [mobile/README.md](mobile/README.md). Short version (PowerShell, in the project folder):

```powershell
powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1
```

The APK appears in `mobile\dist\`. Copy it to an Android phone and open it (allow installing from this source), or
install it with `adb install -r <apk>`.

**Lesion gate (rejects photos without a skin lesion, including healthy skin).** Upload `colab_gate.ipynb` to Colab,
choose a T4 GPU and run all cells (about 30 minutes; when asked, allow Drive access so that a copy of the result is
kept there). Unzip the downloaded `gate_model.zip` into `mobile/assets/model/` and build the app again. Then try it with your own photos of healthy hands and face.

## E. Frequent problems

| Symptom | Solution |
|---|---|
| `The zip on Drive is an OLD version of the code` | upload the new `skin-domain-shift.zip` and replace the old one |
| Section 7: `export check failed`, or the zip cell reports missing files | read the `export check` lines; after a fix, re-run only the export with section 7b (CPU runtime, section 1 first) |
| `Could not find ISIC labels` / `Could not build the PAD-UFES-20 table` | run the inspect cell and check the folder layout it prints |
| `CUDA out of memory` | add `--batch_size 32` to the `COMMON` line |
| Kaggle asks for a login | add the token as Colab Secrets (part B) or use `DATA_SOURCE = "drive"` |
| Very slow | check that the GPU runtime is on (`torch.cuda.is_available()`) |
| App: "No model in this build" | put the three files of `mobile_model.zip` into `mobile/assets/model/` and rebuild |
| App: "Self-check FAILED" | the three model files do not belong together; copy all three from the same zip |
| `flutter` crashes with odd errors in this folder | the folder name contains non-ASCII letters; use `build_apk.ps1` |
