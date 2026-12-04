import json

import numpy as np
import pytest
import torch

from domainshift import export
from domainshift.export import CACHE_SIZE, MobileModel, parity_image, run_onnx, within_tolerance, write_bundle
from domainshift.models import Classifier
from domainshift.pipeline import archive, run_state
from domainshift.protocol import is_outdated, protocol_version


def test_protocol_versions_mark_only_the_changed_recipes():
    assert protocol_version("baseline") == 1
    assert protocol_version("smartphone_aug") == 2 and protocol_version("dann") == 2
    for k in ("5", "10", "20", "50"):
        assert protocol_version("finetune", subset_size=k, init_name="baseline") == 1
        assert protocol_version("finetune", subset_size=k, init_name="smartphone_aug") == 2
    assert protocol_version("finetune", subset_size="all", init_name="baseline") == 2
    # configs of the first Colab run have no "protocol" key
    assert not is_outdated({"method": "baseline"})
    assert not is_outdated({"method": "finetune", "subset_size": "20", "init_name": "baseline"})
    assert is_outdated({"method": "dann"})
    assert is_outdated({"method": "finetune", "subset_size": "all", "init_name": "baseline"})
    assert not is_outdated({"method": "dann", "protocol": 2})
    with pytest.raises(ValueError):
        protocol_version("unknown")


def _finished(d, **cfg):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "done.json").write_text("{}")


def test_run_state_and_archiving_keep_the_old_run(tmp_path):
    runs = tmp_path / "runs"
    d = runs / "seed0" / "dann_fold0"
    assert run_state(d, 2, "dann") == ("new", None)
    _finished(d, name="dann", method="dann")
    assert run_state(d, 2, "dann") == ("outdated", 1)
    dest = archive(d, runs, 1)
    assert not d.exists() and dest == runs / "_superseded" / "seed0" / "dann_fold0__protocol1"
    assert (dest / "done.json").exists()  # nothing is deleted
    _finished(d, name="dann", method="dann", protocol=2)
    assert run_state(d, 2, "dann") == ("done", 2)
    assert run_state(d, 2, "other_name")[0] == "outdated"  # e.g. the deployment recipe changed
    partial = runs / "seed0" / "smartphone_aug"
    partial.mkdir(parents=True)
    (partial / "protocol.json").write_text(json.dumps({"protocol": 2}))
    assert run_state(partial, 2, "smartphone_aug") == ("partial", 2)
    (partial / "protocol.json").unlink()
    (partial / "history.csv").write_text("epoch\n1\n")
    assert run_state(partial, 2, "smartphone_aug") == ("outdated", 1)


def test_exported_onnx_matches_pytorch_and_the_evaluation_path(tmp_path):
    torch.manual_seed(0)
    model = Classifier("resnet18", 6, pretrained=False).eval()
    module = MobileModel(model, 96).eval()
    info = write_bundle(module, tmp_path, {"placeholder": True, "evaluation": None})  # raises if the outputs differ
    assert info["export_checks"]["max_abs_diff_onnx_vs_pytorch"] < 1e-4
    assert info["export_checks"]["max_abs_diff_wrapper_vs_evaluation"] < 1e-5
    parity = json.loads((tmp_path / "parity.json").read_text())
    assert parity["onnx_sha256"] == info["onnx_sha256"] and parity["cam_shape"] == [1, 6, 3, 3]
    probs, _ = run_onnx(tmp_path / "skin_lesion.onnx", parity_image()[None])
    assert probs.shape == (1, 6) and np.allclose(probs, parity["probabilities"], atol=1e-6)
    assert abs(float(probs.sum()) - 1) < 1e-5


def test_noise_gets_a_looser_limit_but_real_errors_fail_everywhere():
    small = {"probabilities": 5e-5, "cam": 4e-3, "wrapper": 1e-7}  # float32 noise on an extreme input
    assert within_tolerance("noise", small) and not within_tolerance("picture", small)
    rounding = {"probabilities": 1.8e-4, "cam": 2.6e-3, "wrapper": 1.2e-4}  # measured for the deployed model on noise
    assert within_tolerance("noise", rounding) and not within_tolerance("picture", rounding)
    assert not within_tolerance("noise", {"probabilities": 0.2, "cam": 0.3, "wrapper": 0.0})  # a broken export
    assert not within_tolerance("noise", {"probabilities": 0.0, "cam": 0.0, "wrapper": 2e-2})  # wrong preprocessing
    assert not within_tolerance("picture", {"probabilities": 0.0, "cam": 0.0, "wrapper": 7e-4})
    assert not within_tolerance("picture", {"probabilities": float("nan"), "cam": 0.0, "wrapper": 0.0})


def test_a_failed_export_check_keeps_the_previous_files(tmp_path, monkeypatch):
    torch.manual_seed(0)
    module = MobileModel(Classifier("resnet18", 6, pretrained=False).eval(), 96).eval()
    write_bundle(module, tmp_path, {"placeholder": True, "evaluation": None})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real = export.run_onnx

    def wrong_outputs(path, pixels, outputs=("probabilities", "cam")):  # as if the ONNX file computed something else
        return [v + 0.05 if name == "probabilities" else v for name, v in zip(outputs, real(path, pixels, outputs))]

    monkeypatch.setattr(export, "run_onnx", wrong_outputs)
    with pytest.raises(SystemExit, match="export check failed"):
        write_bundle(module, tmp_path, {"placeholder": True, "evaluation": None})
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before  # no half-written bundle, no draft left


def test_cam_equals_gradcam_for_this_architecture():
    from domainshift.gradcam import grad_cam
    torch.manual_seed(1)
    model = Classifier("resnet18", 6, pretrained=False).eval()
    pixels = torch.randint(0, 256, (1, CACHE_SIZE, CACHE_SIZE, 3), dtype=torch.uint8)
    module = MobileModel(model, 128).eval()
    with torch.no_grad():
        probs, cam, _ = module(pixels)
    x = torch.nn.functional.interpolate(pixels.permute(0, 3, 1, 2).float() / 255, size=(128, 128), mode="bilinear",
                                        align_corners=False)
    gcam, _, cls = grad_cam(model, x)
    assert int(cls[0]) == int(probs.argmax())
    app_cam = torch.nn.functional.interpolate(cam[:, cls], size=(128, 128), mode="bilinear", align_corners=False)[0, 0]
    assert torch.allclose(app_cam / app_cam.amax().clamp(min=1e-8), gcam[0], atol=1e-5)
