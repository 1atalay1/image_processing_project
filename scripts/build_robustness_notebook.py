"""Generate colab_robustness.ipynb: robustness of the trained models on held-out PAD-UFES-20 under image degradations
(run: python scripts/build_robustness_notebook.py).

The notebook carries the code and the split table it needs, so only the notebook has to be uploaded to Colab. The model
checkpoints of the study are read from Google Drive.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = "/content/robustness_code"
MODULES = ("labels.py", "metrics.py", "augment.py", "models.py", "robustness.py")
cells = []


def _lines(text: str) -> list[str]:
    parts = text.strip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + parts[-1:]


def md(text: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)})


def expected_clean() -> dict:
    """Seed-0 balanced accuracy of the study on the 2,298 PAD-UFES-20 images, to check that the right models are used."""
    with open(ROOT / "result" / "report" / "table_per_seed.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wanted = ("baseline", "smartphone_aug", "ft_baseline_kall", "ft_smartphone_aug_kall")
    return {r["run"]: round(float(r["ba"]), 4) for r in rows if r["run"] in wanted and r["seed"] == "0"}


md("""
# Robustness on held-out PAD-UFES-20

How much does each trained model lose when the smartphone photo is degraded (noise, blur, low contrast, bad lighting,
colour cast, low resolution, JPEG compression, cluttered background)? No training: about 10-15 minutes on a T4 GPU.

1. `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`; allow access to Google Drive.
2. The models are read from the Drive folder of the study (`skin_domain_shift*/runs`).
3. At the end **`robustness.json`** is downloaded. Put it into the project as `result/robustness/robustness.json`.
""")

code("""
import torch
assert torch.cuda.is_available(), "Switch on a GPU: Runtime > Change runtime type > T4 GPU, then Runtime > Run all."
print(torch.__version__, "|", torch.cuda.get_device_name(0))
from google.colab import drive
drive.mount('/content/drive')
""")

md("## 1. Code and split table")
code(f"!mkdir -p {CODE_DIR}/domainshift && touch {CODE_DIR}/domainshift/__init__.py")
for name in MODULES:
    source = (ROOT / "domainshift" / name).read_text(encoding="utf-8")
    code(f"%%writefile {CODE_DIR}/domainshift/{name}\n{source}")
splits = (ROOT / "result" / "report" / "splits_pad.csv").read_text(encoding="utf-8")
code(f"%%writefile {CODE_DIR}/splits_pad.csv\n{splits}")

md("## 2. Find the models and prepare PAD-UFES-20")
code(f"""
import glob, os, sys
sys.path.insert(0, '{CODE_DIR}')
needed = ['baseline', 'smartphone_aug'] + [f'{{r}}_fold{{k}}' for r in ('ft_baseline_kall', 'ft_smartphone_aug_kall')
                                           for k in range(5)]
found = [d for d in glob.glob('/content/drive/MyDrive/skin_domain_shift*/runs')
         if all(os.path.exists(f'{{d}}/seed0/{{n}}/model.pt') for n in needed)]
assert found, 'No complete set of seed-0 models found under MyDrive/skin_domain_shift*/runs.'
RUNS = max(found, key=lambda d: os.path.getmtime(f'{{d}}/seed0/ft_smartphone_aug_kall_fold0/model.pt'))
print('models:', RUNS)

PREP = '/content/robustness_prep'
cache = os.path.join(os.path.dirname(RUNS), 'prep')
if all(os.path.exists(f'{{cache}}/{{n}}') for n in ('pad_manifest.csv', 'pad_256.npy', 'prep_meta.json')):
    !mkdir -p {{PREP}} && cp "{{cache}}/pad_manifest.csv" "{{cache}}/pad_256.npy" "{{cache}}/prep_meta.json" {{PREP}}/
    print('image cache copied from Drive')
else:
    !pip -q install kagglehub
    import kagglehub
    from domainshift.robustness import build_pad_cache
    build_pad_cache(kagglehub.dataset_download("mahdavi1202/skin-cancer"), '{CODE_DIR}/splits_pad.csv', PREP)
    print('image cache built from the Kaggle copy')
""")

md("## 3. Check that the clean results match the study")
code(f"""
from domainshift.robustness import evaluate
EXPECTED = {json.dumps(expected_clean())}
clean = evaluate(RUNS, PREP, '/content/robustness_clean', wanted=[('clean', 0)])
bad = []
for recipe, value in EXPECTED.items():
    got = clean['recipes'][recipe][0]['balanced_acc']
    print(f'{{recipe:24s}} balanced accuracy {{got:.4f}}  (study {{value:.4f}})')
    if abs(got - value) > 0.01:
        bad.append(recipe)
print(clean['clean_vs_stored_predictions'])
assert not bad, f'These models do not reproduce the study results: {{bad}}. Read the output above.'
""")

md("## 4. All degradations (about 10 minutes)")
code("""
result = evaluate(RUNS, PREP, '/content/robustness_out')
""")

md("## 5. Result")
code("""
import shutil
from google.colab import files
shutil.copy('/content/robustness_out/robustness.json', os.path.join(os.path.dirname(RUNS), 'robustness.json'))
files.download('/content/robustness_out/robustness.json')
""")


def build() -> dict:
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                          "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for i, cell in enumerate(cells):
        cell["id"] = f"rob-{i:02d}"
    out = ROOT / "colab_robustness.ipynb"
    out.write_bytes((json.dumps(build(), indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {out} ({len(cells)} cells)")
