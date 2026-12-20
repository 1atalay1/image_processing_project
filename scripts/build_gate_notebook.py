"""Generate colab_gate.ipynb, which trains the lesion gate on Google Colab (run: python scripts/build_gate_notebook.py).

The notebook carries the two modules it needs (domainshift/augment.py and domainshift/gate.py), so only the notebook has
to be uploaded to Colab.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = "/content/gate_code"
cells = []


def _lines(text: str) -> list[str]:
    parts = text.strip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + parts[-1:]


def md(text: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})


def code(text: str):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)})


md("""
# Lesion gate: "is this a close-up of a skin lesion?"

Trains a small second model that runs **before** the six-class classifier in the app, so that cars, objects, hands, faces
and healthy skin are rejected instead of getting a diagnosis.

1. `Runtime → Change runtime type → T4 GPU`
2. `Runtime → Run all` (about 30 minutes). Right at the start Google Drive asks for access: allow it, so that a copy of
   the result is saved there.
3. At the end **`gate_model.zip`** is downloaded; unzip it into `mobile/assets/model/`.

Data used (downloaded by this notebook): PAD-UFES-20 (CC BY 4.0), MILK10k (CC BY-NC), 11k Hands (academic use),
FairFace (CC BY 4.0), COCO val2017, and Imagenette + flower photos for testing only.
""")

code("""
import torch
assert torch.cuda.is_available(), "Switch on a GPU: Runtime > Change runtime type > T4 GPU, then Runtime > Run all."
print(torch.__version__, "|", torch.cuda.get_device_name(0))

# ask for Drive now, while you are still here, not after 30 minutes
from google.colab import drive
try:
    drive.mount('/content/drive')
except Exception as exc:
    print('Continuing without a copy on Drive:', exc)
""")

md("## 1. Code")
code(f"!mkdir -p {CODE_DIR}/domainshift && touch {CODE_DIR}/domainshift/__init__.py")
for name in ("augment.py", "gate.py"):
    source = (ROOT / "domainshift" / name).read_text(encoding="utf-8")
    code(f"%%writefile {CODE_DIR}/domainshift/{name}\n{source}")

code(f"""
!pip -q install onnx onnxruntime onnxscript kagglehub
import subprocess, sys
# stop here, not after the download and the training, if the model cannot be written on this machine
check = subprocess.run([sys.executable, '-c', 'from domainshift.gate import preflight; preflight()'],
                       cwd='{CODE_DIR}', capture_output=True, text=True)
print(check.stdout[-3000:], check.stderr[-3000:])
assert check.returncode == 0, 'The setup failed. Read the output above.'
""")

md("## 2. Data (about 5.5 GB, 5-10 minutes)")
code("""
import glob, os, kagglehub
DATA = '/content/gate_data'
os.makedirs(DATA, exist_ok=True)
PAD = kagglehub.dataset_download("mahdavi1202/skin-cancer")
HANDS = kagglehub.dataset_download("shyambhu/hands-and-palm-images-dataset")
downloads = {
    'milk10k.zip': 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/milk10k.zip',
    'val2017.zip': 'http://images.cocodataset.org/zips/val2017.zip',
    'imagenette.tgz': 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz',
    'flowers.tgz': 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz',
    'fairface.parquet': 'https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/0.25/'
                        'validation-00000-of-00001-951dbd63c8724ee1.parquet',
}
for name, url in downloads.items():
    print(name)
    !wget -q --show-progress -O "{DATA}/{name}" "{url}"
!unzip -q -o "{DATA}/milk10k.zip" -d "{DATA}/milk"
!unzip -q -o "{DATA}/val2017.zip" -d "{DATA}/coco"
!tar -xzf "{DATA}/imagenette.tgz" -C "{DATA}"
!tar -xzf "{DATA}/flowers.tgz" -C "{DATA}"
""")

code("""
def count(root):
    return sum(p.lower().endswith(('.jpg', '.jpeg', '.png')) for p in glob.glob(f'{root}/**/*', recursive=True))

expected = {PAD: 2200, HANDS: 10000, f'{DATA}/milk': 10000, f'{DATA}/coco': 4900,
            f'{DATA}/imagenette2-160/val': 3900, f'{DATA}/flower_photos': 3600}
for root, least in expected.items():
    n = count(root)
    print(f'{n:6d} images  {root}')
    assert n >= least, f'A download is incomplete or its layout changed: {root}. Read the output above.'
assert os.path.getsize(f'{DATA}/fairface.parquet') > 60e6, 'The FairFace download failed. Read the output above.'
""")

md("## 3. Train, choose the threshold, test and export (about 20 minutes)")
code(f"""
%cd {CODE_DIR}
!python -m domainshift.gate --pad "{{PAD}}" --milk "{{DATA}}/milk" --hands "{{HANDS}}" --faces "{{DATA}}/fairface.parquet" --coco "{{DATA}}/coco" --imagenette "{{DATA}}/imagenette2-160/val" --flowers "{{DATA}}/flower_photos" --out /content/gate_out
""")

md("## 4. Result")
code("""
import json, os, shutil, zipfile
from google.colab import files
OUT = '/content/gate_out'
names = ['gate.onnx', 'gate_info.json', 'gate_parity.json', 'gate_report.json']
missing = [n for n in names if not os.path.exists(f'{OUT}/{n}')]
assert not missing, f'Training did not finish (missing: {missing}). Read the output of the cell above.'
s = json.load(open(f'{OUT}/gate_report.json'))['summary']
print(f"lesion photos accepted:        {s['lesion_accepted']:.1%}   (aim: at least 97%)")
print(f"healthy skin rejected:         {s['healthy_skin_rejected']:.1%}   (aim: at least 95%)")
print(f"everyday objects rejected:     {s['objects_rejected']:.1%}")
print(f"never-seen picture kinds:      {s['unseen_rejected']:.1%} rejected")
if s['lesion_accepted'] < 0.97 or s['healthy_skin_rejected'] < 0.95:
    print('Below the aim: check these numbers before using the model.')
with zipfile.ZipFile('/content/gate_model.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(f'{OUT}/{n}', n)
if os.path.isdir('/content/drive/MyDrive'):
    os.makedirs('/content/drive/MyDrive/skin_domain_shift', exist_ok=True)
    shutil.copy('/content/gate_model.zip', '/content/drive/MyDrive/skin_domain_shift/gate_model.zip')
    print('A copy is on Drive: MyDrive/skin_domain_shift/gate_model.zip')
else:
    print('Drive is not connected, so there is no copy there.')
files.download('/content/gate_model.zip')
""")


def build() -> dict:
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                          "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for i, cell in enumerate(cells):
        cell["id"] = f"gate-{i:02d}"
    out = ROOT / "colab_gate.ipynb"
    out.write_bytes((json.dumps(build(), indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {out} ({len(cells)} cells)")
