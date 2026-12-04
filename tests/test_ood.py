import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from domainshift import ood
from domainshift.export import MobileModel, check_inputs, run_onnx, write_bundle
from domainshift.models import Classifier

ASSETS = Path(__file__).resolve().parents[1] / "mobile" / "assets" / "model"


def test_energy_is_temperature_times_logsumexp():
    z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1000.0, 1000.0, -5.0]])
    expected = np.log(np.exp(z[:2]).sum(1))
    assert np.allclose(ood.energy_score(z[:2]), expected)
    assert np.isclose(ood.energy_score(z)[2], 1000 + np.log(2))  # no overflow
    assert np.isclose(ood.energy_score(z[0], temperature=2.0), 2 * np.log(np.exp(z[0] / 2).sum()))
    # a constant shift of the logits moves the energy but not the softmax: the information the MSP throws away
    assert np.isclose(ood.energy_score(z[0] + 4) - ood.energy_score(z[0]), 4)
    assert np.isclose(ood.msp_score(z[0] + 4), ood.msp_score(z[0]))
    assert np.isclose(ood.msp_score(np.array([0.0, np.log(3)])), 0.75)
    with pytest.raises(ValueError):
        ood.ood_score(z, "odin")


@pytest.mark.parametrize("n", [1, 7, 20, 101, 1000])
@pytest.mark.parametrize("tpr", [0.8, 0.95, 1.0])
def test_threshold_accepts_at_least_the_target_share(n, tpr):
    s = np.random.default_rng(n).normal(size=n)
    t = ood.calibrate_threshold(s, tpr)
    assert ood.accepted(s, t).mean() >= tpr - 1e-12
    # and it is the strictest such threshold: any higher one among the scores accepts too few
    higher = s[s > t]
    if higher.size:
        assert ood.accepted(s, higher.min()).mean() < tpr


def test_auroc():
    assert ood.auroc([2, 3, 4], [0, 1]) == 1.0
    assert ood.auroc([0, 1], [2, 3]) == 0.0
    assert ood.auroc([1, 1], [1, 1]) == 0.5
    a, b = np.random.default_rng(0).normal(1, 1, 300), np.random.default_rng(1).normal(0, 1, 200)
    brute = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
    assert np.isclose(ood.auroc(a, b), brute)


def _bundle(tmp_path):
    torch.manual_seed(0)
    module = MobileModel(Classifier("resnet18", 6, pretrained=False).eval(), 96).eval()
    write_bundle(module, tmp_path, {"placeholder": True, "evaluation": None})
    return module


def test_new_exports_have_logits_that_match_pytorch(tmp_path):
    module = _bundle(tmp_path)
    parity = json.loads((tmp_path / "parity.json").read_text())
    for _, _, img in check_inputs():
        probs, _, logits = run_onnx(tmp_path / "skin_lesion.onnx", img[None], ("probabilities", "cam", "logits"))
        with torch.no_grad():
            ref = module(torch.from_numpy(img[None]))[2].numpy()
        assert np.allclose(logits, ref, atol=1e-4)
        assert np.allclose(torch.softmax(torch.from_numpy(logits), 1).numpy(), probs, atol=1e-6)
    assert len(parity["logits"]) == 6


def test_add_logits_keeps_the_old_outputs_bit_identical(tmp_path):
    import onnx
    _bundle(tmp_path)
    # an "old" export: the same model without the logits output
    model = onnx.load(str(tmp_path / "skin_lesion.onnx"))
    keep = [o for o in model.graph.output if o.name != "logits"]
    del model.graph.output[:]
    model.graph.output.extend(keep)
    onnx.save(model, str(tmp_path / "skin_lesion.onnx"))
    info = json.loads((tmp_path / "model_info.json").read_text())
    info["onnx_sha256"] = hashlib.sha256((tmp_path / "skin_lesion.onnx").read_bytes()).hexdigest()
    (tmp_path / "model_info.json").write_text(json.dumps(info))
    old = {name: run_onnx(tmp_path / "skin_lesion.onnx", img[None]) for name, _, img in check_inputs()}

    new_info = ood.add_logits_to_bundle(tmp_path)
    path = tmp_path / "skin_lesion.onnx"
    assert new_info["onnx_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "parity.json").read_text())["onnx_sha256"] == new_info["onnx_sha256"]
    for name, _, img in check_inputs():
        p, c, z = run_onnx(path, img[None], ("probabilities", "cam", "logits"))
        assert np.array_equal(p, old[name][0]) and np.array_equal(c, old[name][1])
        assert np.allclose(torch.softmax(torch.from_numpy(z), 1).numpy(), p, atol=1e-6)
    ood.add_logits_to_bundle(tmp_path)  # running it twice changes nothing
    assert hashlib.sha256(path.read_bytes()).hexdigest() == new_info["onnx_sha256"]


def test_calibrate_writes_a_threshold_the_app_can_use(tmp_path):
    from PIL import Image
    _bundle(tmp_path)
    rng = np.random.default_rng(0)
    folders = {"lesions": tmp_path / "lesions", "noise": tmp_path / "noise"}
    for name, folder in folders.items():
        folder.mkdir()
        for i in range(12):
            img = check_inputs()[0][2] if name == "lesions" else rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
            if name == "lesions":
                img = np.clip(img.astype(int) + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(folder / f"{i}.png")
    block = ood.calibrate(tmp_path, [folders["lesions"]], [folders["noise"]], holdout=0.5, write=True)
    info = json.loads((tmp_path / "model_info.json").read_text())
    assert info["ood"] == json.loads(json.dumps(block))
    assert block["score"] == "energy" and block["temperature"] == 1.0 and block["target_tpr"] == 0.95
    assert block["onnx_sha256"] == info["onnx_sha256"]
    cal = block["calibration"]
    assert cal["n_calibration"] == 6 and cal["n_holdout"] == 6
    assert cal["energy"]["tpr_calibration"] >= 0.95 and set(cal["energy"]["ood"]) == {"noise"}
    assert "msp" in cal  # reported for comparison


@pytest.mark.skipif(not (ASSETS / "skin_lesion.onnx").exists(), reason="no bundled model")
def test_bundled_model_has_logits_and_a_threshold_for_this_file():
    info = json.loads((ASSETS / "model_info.json").read_text())
    parity = json.loads((ASSETS / "parity.json").read_text())
    sha = hashlib.sha256((ASSETS / "skin_lesion.onnx").read_bytes()).hexdigest()
    assert info["onnx_sha256"] == parity["onnx_sha256"] == info["ood"]["onnx_sha256"] == sha
    assert info["ood"]["score"] == "energy" and info["ood"]["target_tpr"] == 0.95
    size = info["input"]["shape"][1]
    import base64
    px = np.frombuffer(base64.b64decode(parity["pixels_base64"]), np.uint8).reshape(1, size, size, 3)
    p, z = run_onnx(ASSETS / "skin_lesion.onnx", px, ("probabilities", "logits"))
    assert np.allclose(p[0], parity["probabilities"], atol=1e-6) and np.allclose(z[0], parity["logits"], atol=1e-5)
