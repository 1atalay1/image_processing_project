"""The computer demo (scripts/predict_photo.py) on the demo photos of the course, if the app's models are present."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "mobile" / "assets" / "model"

pytestmark = pytest.mark.skipif(not ((MODELS / "gate.onnx").exists() and (MODELS / "skin_lesion.onnx").exists()),
                                reason="the app's model files are not present")


def load_script():
    spec = importlib.util.spec_from_file_location("predict_photo", ROOT / "scripts" / "predict_photo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_photos(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    demo = load_script()
    demo.main([str(ROOT / "ceng471" / "demo" / "lesion.jpg"), "--out", str(tmp_path / "lesion.png")])
    lesion = capsys.readouterr().out
    demo.main([str(ROOT / "ceng471" / "demo" / "healthy_skin.jpg"), "--out", str(tmp_path / "skin.png")])
    skin = capsys.readouterr().out
    assert "-> accepted" in lesion and "NV" in lesion
    assert "no skin lesion found" in skin and "MEL" not in skin
    assert (tmp_path / "lesion.png").stat().st_size > 0 and (tmp_path / "skin.png").stat().st_size > 0
