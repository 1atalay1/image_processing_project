"""Build skin-domain-shift.zip (the package uploaded to Google Drive for Colab) from the repository sources.

    python scripts/make_zip.py

The zip has one top folder, skin-domain-shift/, as the notebook expects. The mobile app, results and local files are
not included. Timestamps are fixed so that unchanged sources give an identical zip.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "skin-domain-shift"
FILES = ["README.md", "USER_GUIDE.md", "requirements.txt", "pytest.ini"]
FOLDERS = ["domainshift", "scripts", "tests"]
NOTEBOOK = ("colab_pipeline.ipynb", "notebooks/colab_pipeline.ipynb")  # (repository path, path inside the zip)
STAMP = (2026, 1, 1, 0, 0, 0)


def sources() -> list[tuple[Path, str]]:
    out = [(ROOT / f, f) for f in FILES]
    for folder in FOLDERS:
        out += [(p, p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / folder).rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    out.append((ROOT / NOTEBOOK[0], NOTEBOOK[1]))
    missing = [str(p) for p, _ in out if not p.exists()]
    if missing:
        raise SystemExit(f"missing source files: {missing}")
    return out


def main():
    target = ROOT / f"{TOP}.zip"
    files = sources()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            info = zipfile.ZipInfo(f"{TOP}/{name}", STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    print(f"wrote {target} ({len(files)} files, {target.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
