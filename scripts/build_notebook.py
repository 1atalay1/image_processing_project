"""Generate colab_pipeline.ipynb in the repository root (run: python scripts/build_notebook.py)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Domain shift: ISIC 2019 (dermoscopy) → PAD-UFES-20 (smartphone)

This notebook runs the **whole project** on Google Colab.

| Section | What it does | Output |
|---|---|---|
| 3 | Data preparation: label harmonization (6 shared classes), lesion-/patient-level splits, image cache | `prep/` |
| 5a | **Baseline** CNN (ISIC 2019), in-domain evaluation, zero-shot test on PAD-UFES-20 | `runs/seed<S>/baseline` |
| 5b | **Smartphone-style augmentation** | `runs/seed<S>/smartphone_aug` |
| 5c | **Fine-tuning** on k labeled target images per class | `runs/seed<S>/ft_*` |
| 5d | **DANN** (domain-adversarial adaptation with unlabeled target images) | `runs/seed<S>/dann_fold*` |
| 5e | DANN with a second λ (sensitivity check, seed 0) | `runs/seed0/dann_l0.1_fold*` |
| 6 | Tables, figures, **Grad-CAM**, feature space, **written report** | `runs/report`, `runs/gradcam`, `runs/features` |
| 7 | **Model for the Android app** (ONNX) | `runs/deploy/mobile_model` |

**First:** `Runtime → Change runtime type → T4 GPU`.
Every step is resumable: after a disconnect, run the same cells again. Finished runs are skipped. Runs made with the
first version of the code that are affected by the fixes are detected automatically and trained again; the old ones are
moved to `runs/_superseded/` (nothing is deleted).
""")

code("""
import torch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE -> Runtime > Change runtime type > T4 GPU")
""")

md("""
## 1. Google Drive and code

Upload the **new** `skin-domain-shift.zip` to `MyDrive/skin_domain_shift/`, **replacing the old one** (if the file is
missing, the cell asks you to upload it). Code, prepared data, runs and results stay on Drive.
""")

code(r"""
import os
from google.colab import drive
drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive/skin_domain_shift'   # persistent
WORK  = '/content/work'                               # fast local disk (image cache)
os.makedirs(DRIVE, exist_ok=True); os.makedirs(WORK, exist_ok=True)

ZIP = f'{DRIVE}/skin-domain-shift.zip'
if not os.path.exists(ZIP):
    from google.colab import files
    up = files.upload()                                # choose skin-domain-shift.zip
    open(ZIP, 'wb').write(up['skin-domain-shift.zip'])
!rm -rf /content/skin-domain-shift
!unzip -oq "{ZIP}" -d /content
import re
found = re.search(r'__version__ = "(\d+)\.(\d+)', open('/content/skin-domain-shift/domainshift/__init__.py').read())
assert found and (int(found[1]), int(found[2])) >= (2, 2), (
    "The zip on Drive is an OLD version of the code. Rename or delete it, upload the new skin-domain-shift.zip and run "
    "this cell again.")
%cd /content/skin-domain-shift
!pip -q install kagglehub scikit-learn matplotlib tqdm onnx onnxruntime onnxscript
""")

md("""
## 2. Datasets

**Option A (recommended): download from Kaggle.** If Kaggle asks you to sign in: kaggle.com → Settings → API →
*Create New Token*, then add `KAGGLE_USERNAME` and `KAGGLE_KEY` under 🔑 **Secrets** in Colab and enable notebook access.

**Option B: from Drive.** Put the two datasets as zip files in `MyDrive/skin_domain_shift/data/isic.zip` and `.../pad.zip`.
""")

code("""
DATA_SOURCE = "kaggle"      # "kaggle" or "drive"

if DATA_SOURCE == "kaggle":
    import kagglehub
    try:
        from google.colab import userdata
        os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
        os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
    except Exception:
        pass                                           # without secrets the download is tried anonymously
    ISIC_ROOT = kagglehub.dataset_download("salviohexia/isic-2019-skin-lesion-images-for-classification")
    PAD_ROOT  = kagglehub.dataset_download("mahdavi1202/skin-cancer")
else:
    !mkdir -p /content/data/isic /content/data/pad
    !unzip -oq "{DRIVE}/data/isic.zip" -d /content/data/isic
    !unzip -oq "{DRIVE}/data/pad.zip" -d /content/data/pad
    ISIC_ROOT, PAD_ROOT = '/content/data/isic', '/content/data/pad'
print(ISIC_ROOT); print(PAD_ROOT)
""")

md("""
(Optional) print the folder structure of both datasets. Needed only if the next step cannot find files or labels.
""")

code("""
!python scripts/inspect_datasets.py "{ISIC_ROOT}" "{PAD_ROOT}" 2>&1 | head -200
""")

md("""
## 3. Data preparation

* ISIC 2019 → the 6 shared classes (DF and VASC removed), **lesion-level** 70/10/20 train/val/test split (an image
  without `lesion_id` forms its own group).
* PAD-UFES-20 → ACK→AK, NEV→NV, SEK→BKL; **patient-level** 5 folds.
* Images are cached once as 256×256 uint8 (about 10–20 min for ISIC).

A cache saved on Drive by an earlier session is reused.
""")

code("""
PREP, PREP_DRIVE = f'{WORK}/prep', f'{DRIVE}/prep'
SAVE_CACHE_TO_DRIVE = True        # reuse it in the next session (about 6 GB on Drive)

if not os.path.exists(f'{PREP}/prep_meta.json') and os.path.exists(f'{PREP_DRIVE}/prep_meta.json'):
    !cp -r "{PREP_DRIVE}" "{PREP}"
    print("prepared cache copied from Drive")
if not os.path.exists(f'{PREP}/prep_meta.json'):
    !python -m domainshift.prepare --isic_root "{ISIC_ROOT}" --pad_root "{PAD_ROOT}" --out_dir "{PREP}" --cache_size 256 --n_folds 5
    if SAVE_CACHE_TO_DRIVE:
        !mkdir -p "{PREP_DRIVE}" && cp -r "{PREP}"/* "{PREP_DRIVE}"/
print(open(f'{PREP}/summary.txt').read())
""")

md("""
## Settings
`ARCH` = `efficientnet_b0` (used by the app) or `resnet50`. `SEEDS = [0, 1, 2]` repeats every run with three training
seeds and reports the mean ± standard deviation. All three seeds (and the λ check in 5e) take about **8 hours** of GPU
time and about 3 GB on Drive. A free Colab session may stop before that: run the cells again in a new session,
finished runs are skipped and an interrupted one resumes. Use `SEEDS = [0]` for a single-seed study.
""")

code("""
RUNS  = f'{DRIVE}/runs'
ARCH  = 'efficientnet_b0'
SEEDS = [0, 1, 2]
FOLDS = [0, 1, 2, 3, 4]
COMMON = (f'--prep_dir "{PREP}" --runs_dir "{RUNS}" --arch {ARCH} '
          f'--seeds {" ".join(map(str, SEEDS))} --folds {" ".join(map(str, FOLDS))}')
os.makedirs(f'{RUNS}/report', exist_ok=True)
""")

md("""
Augmentation check. Rows: ISIC original / standard augmentation / smartphone augmentation (two draws) / **real**
PAD-UFES-20 photos. The picture is saved with the results.
""")

code("""
!python scripts/visualize_aug.py --prep_dir "{PREP}" --out "{RUNS}/report/aug_preview.png"
from IPython.display import Image, display
display(Image(f'{RUNS}/report/aug_preview.png'))
""")

md("""
## 4. (Optional) Quick test: check in about 10 minutes that everything works
2 epochs, 2000 images, one fold, in a separate folder. The numbers are meaningless.
""")

code("""
QUICK = f'{WORK}/runs_quick'
!python -m domainshift.pipeline --prep_dir "{PREP}" --runs_dir "{QUICK}" --folds 0 --epochs 2 --limit_train 2000 --ft_sizes 5 --ft_epochs 2 --n_boot 200
""")

md("""
## 5. Experiments

First see what will be skipped and what will be trained. Finished runs made with the current recipes are skipped; runs
made with an older recipe move to `runs/_superseded/` and are trained again. One seed (57 runs) took about **2 hours**
on a T4 in our run. Once all three seeds have run, the plan reads **`171 up to date`**; if it unexpectedly offers to
train runs that should exist, check the Drive folder before training (training them again changes their numbers).
""")

code("""
!python -m domainshift.pipeline {COMMON} --stages baseline aug finetune dann --dry_run
""")

md("### 5a. Baseline (ISIC 2019, standard augmentation) and in-domain results")
code("""
!python -m domainshift.pipeline {COMMON} --stages baseline
""")
code("""
# in-domain (ISIC test, lesion-level split) and cross-domain zero-shot (all of PAD-UFES-20) with confidence intervals;
# written to baseline/eval/, the files of the training run are not touched
!python -m domainshift.evaluate --ckpt "{RUNS}/seed0/baseline/model.pt" --prep_dir "{PREP}" --domain isic --split test
!python -m domainshift.evaluate --ckpt "{RUNS}/seed0/baseline/model.pt" --prep_dir "{PREP}" --domain pad --split all
""")

md("### 5b. Smartphone-style augmentation")
code("""
!python -m domainshift.pipeline {COMMON} --stages aug
""")

md("""
### 5c. Fine-tuning on a small labeled target subset

In every fold the patients of that fold are the **test set**; from the remaining patients k = 5/10/20/50 labeled images
per class are used. `all` uses every labeled image of the training folds. It is a reference point, **not** an upper
bound (it is class-imbalanced). Both the baseline and the smartphone-augmentation model are used as starting points.
""")
code("""
!python -m domainshift.pipeline {COMMON} --stages finetune
""")

md("""
### 5d. DANN
Source: labeled ISIC. Target: the **unlabeled** images of the four training folds (labels are never read). Test: the
held-out patients of the fold. Both domains get the same padding, so padding cannot reveal the domain.
""")
code("""
!python -m domainshift.pipeline {COMMON} --stages dann --dann_lambda 0.3
""")

md("""
### 5e. DANN sensitivity to λ (about 1.3 hours)
A second DANN with λ = 0.1, trained with seed 0 only (`LAMBDA_SEEDS`). The report compares it with λ = 0.3 on the same
seed, as a sensitivity analysis: the main result stays λ = 0.3, and the better λ must not be picked on the test folds.
Set `RUN_LAMBDA_SENSITIVITY = False` to skip it.
""")
code("""
RUN_LAMBDA_SENSITIVITY = True
LAMBDA_SEEDS = [0]
LAMBDA_SEED_ARGS = " ".join(map(str, LAMBDA_SEEDS))
if RUN_LAMBDA_SENSITIVITY:
    # the second --seeds replaces the one in COMMON
    !python -m domainshift.pipeline {COMMON} --stages dann --dann_lambda 0.1 --dann_tag _l0.1 --seeds {LAMBDA_SEED_ARGS}
""")

md("""
## 6. Tables, figures, Grad-CAM, feature space and the written report
`REPORT.md` is generated from the results: every number and the interpreting sentences come from the tables.
""")
code("""
!python -m domainshift.pipeline {COMMON} --stages report gradcam features writeup
""")
code("""
from IPython.display import Markdown, display
display(Markdown(open(f'{RUNS}/report/REPORT.md').read().split('## 9.')[0]))
""")
code("""
from IPython.display import Image, display
import glob
for p in sorted(glob.glob(f'{RUNS}/report/fig_*.png')) + sorted(glob.glob(f'{RUNS}/gradcam/*.png')) + sorted(glob.glob(f'{RUNS}/features/*.png')):
    print(p); display(Image(p))
""")

md("""
## 7. Model for the Android app

Trains the deployment model (the fine-tuning recipe with the best cross-validated PAD balanced accuracy, now on labeled
images of **all** PAD-UFES-20 patients) with the first seed, exports it to ONNX, checks that ONNX Runtime reproduces
PyTorch and updates `REPORT.md`. The performance stored with the app is the cross-validation mean over all seeds. If the
recipe and the seed did not change, the model trained earlier is kept and only exported again. Then put the three files of `mobile_model.zip` into `mobile/assets/model/` of the repository and build the
app (see `mobile/README.md`).
""")
code("""
DEPLOY_RECIPE = None      # e.g. 'ft_smartphone_aug_k50'; None = best fine-tuned method in the report
extra = f'--deploy_run {DEPLOY_RECIPE}' if DEPLOY_RECIPE else ''
!python -m domainshift.pipeline {COMMON} --stages deploy export writeup {extra}
""")
# zips and downloads the app model, but only a complete and fresh one: after a failed export the old files remain
ZIP_MODEL = """
import hashlib, json, zipfile
from google.colab import files
bundle = f'{RUNS}/deploy/mobile_model'
names = ['skin_lesion.onnx', 'model_info.json', 'parity.json']
missing = [n for n in names if not os.path.exists(f'{bundle}/{n}')]
assert not missing, f"The export did not finish (missing: {missing}). Read the export output above and send it."
sha = hashlib.sha256(open(f'{bundle}/skin_lesion.onnx', 'rb').read()).hexdigest()
assert all(json.load(open(f'{bundle}/{n}'))['onnx_sha256'] == sha for n in names[1:]), (
    "The three files do not belong together; run the export again.")
newest = max(os.path.getmtime(f'{RUNS}/deploy/model/model.pt'), os.path.getmtime(f'{RUNS}/report/table_methods.csv'))
assert os.path.getmtime(f'{bundle}/model_info.json') >= newest, (
    "These files are older than the model or the report, so the last export failed. Read its output and send it.")
with zipfile.ZipFile(f'{DRIVE}/mobile_model.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(f'{bundle}/{n}', n)
files.download(f'{DRIVE}/mobile_model.zip')
"""
code(ZIP_MODEL)

md("""
### 7b. Only the export again (skip this if the cell above downloaded the model)
If only the export failed (the deployment model is already trained): a **CPU** runtime is enough, and neither the data
nor sections 2-6 are needed. Run section 1, then the next cell: it exports and downloads `mobile_model.zip`.
""")
code("""
RUNS = f'{DRIVE}/runs'
!python -m domainshift.export --ckpt "{RUNS}/deploy/model/model.pt" --runs_dir "{RUNS}" --out_dir "{RUNS}/deploy/mobile_model"
""" + ZIP_MODEL)

md("""
## 8. Download the results
Unzip `results.zip` into the `result/` folder of the repository. It contains the tables, figures, the written report,
the metrics, histories and predictions of every run (model weights stay on Drive).
""")
code("""
!rm -f "{DRIVE}/results.zip"
!cd "{RUNS}" && zip -qr "{DRIVE}/results.zip" report gradcam features seed*/*/config.json seed*/*/done.json seed*/*/metrics.json seed*/*/history.csv seed*/*/preds_*.npz $(ls -d deploy/model/config.json deploy/model/metrics.json deploy/mobile_model/model_info.json 2>/dev/null)
from google.colab import files
files.download(f'{DRIVE}/results.zip')
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
for i, cell in enumerate(nb["cells"]):
    cell["id"] = f"cell-{i:02d}"  # stable ids, so regenerating the notebook gives a clean diff
nbf.validate(nb)
out = Path(__file__).resolve().parents[1] / "colab_pipeline.ipynb"
text = nbf.writes(nb)
out.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8", newline="\n")  # LF on every OS
print("wrote", out)
