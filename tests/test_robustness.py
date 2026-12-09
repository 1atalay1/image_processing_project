"""Degradations, the held-out robustness evaluation and the complexity counter."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from domainshift import robustness as rob
from domainshift.labels import CLASSES


def textured(side: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:side, 0:side]
    img = np.stack([120 + 60 * np.sin(xx / 3), 100 + 60 * np.cos(yy / 4), 90 + (xx + yy) % 50], -1)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", list(rob.DEGRADATIONS))
def test_degradation_is_deterministic_and_grows_with_level(name):
    img = textured()
    changes = []
    for level in (1, 2, 3):
        out = rob.degrade(img, name, level, seed=5)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(out, rob.degrade(img, name, level, seed=5))
        changes.append(np.abs(out.astype(int) - img.astype(int)).mean())
    assert changes[0] > 0
    assert changes[2] > changes[0]


def test_filters_keep_flat_images():
    flat = np.full((32, 32, 3), 0.4, dtype=np.float32)
    k = rob.gaussian_kernel(2.0)
    assert abs(float(k.sum()) - 1) < 1e-6
    np.testing.assert_allclose(rob.filter_1d(rob.filter_1d(flat, k, 0), k, 1), flat, atol=1e-6)
    line = rob.motion_kernel(9, 0.7)
    assert abs(float(line.sum()) - 1) < 1e-6
    np.testing.assert_allclose(rob.filter_2d(flat, line.astype(np.float32)), flat, atol=1e-6)


def test_motion_kernel_follows_the_direction():
    horizontal = rob.motion_kernel(9, 0.0)
    r = horizontal.shape[0] // 2
    assert horizontal[r].sum() > 0.7 and horizontal[:, r].sum() < 0.3


def test_heat_overlay_marks_the_hot_corner():
    image = np.full((70, 70, 3), 100, np.uint8)
    cam = np.zeros((7, 7), np.float32)
    cam[0, 0] = 3.0
    out = rob.heat_overlay(image, cam)
    assert out[0, 0, 0] > 180 and out[0, 0, 2] < 50          # red, strongly blended
    assert np.array_equal(out[-1, -1], image[-1, -1])        # nothing where the map is zero


def test_conditions():
    c = rob.conditions()
    assert c[0] == ("clean", 0) and len(c) == 1 + 3 * len(rob.DEGRADATIONS)


def test_evaluate_on_held_out_folds(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    from domainshift.engine import save_model
    from domainshift.models import Classifier

    pad = tmp_path / "pad"
    pad.mkdir()
    rows = []
    for i in range(12):
        name = f"PAT_{i}_1_{i}"
        Image.fromarray(textured(80 + i)).save(pad / f"{name}.png")
        rows.append({"image_id": name, "label": CLASSES[i % 6], "group": f"PAT_{i}", "fold": i % 2})
    with open(tmp_path / "splits_pad.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rob.build_pad_cache(pad, tmp_path / "splits_pad.csv", tmp_path / "prep")

    torch.manual_seed(0)
    cfg = {"arch": "efficientnet_b0", "num_classes": 6, "img_size": 64}
    for name in ("baseline", "ft_x_fold0", "ft_x_fold1"):
        run = tmp_path / "runs" / "seed0" / name
        run.mkdir(parents=True)
        save_model(Classifier("efficientnet_b0", 6, pretrained=False), run / "model.pt", cfg)
    wanted = [("clean", 0), ("noise", 3)]
    out = rob.evaluate(tmp_path / "runs", tmp_path / "prep", tmp_path / "out", recipes=("baseline", "ft_x"),
                       wanted=wanted, workers=1)
    assert out["n_images"] == 12
    assert [c["degradation"] for c in out["recipes"]["ft_x"]] == ["clean", "noise"]
    assert all(0 <= c["balanced_acc"] <= 1 for r in out["recipes"].values() for c in r)
    assert json.loads((tmp_path / "out" / "robustness.json").read_text())["n_images"] == 12


def test_mac_counter():
    torch = pytest.importorskip("torch")
    from domainshift.benchmark import count_macs, count_parameters
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                              torch.nn.Linear(4, 2))
    assert count_macs(net, size=8) == 8 * 8 * 4 * 3 * 3 * 3 + 4 * 2
    assert count_parameters(net) == (3 * 3 * 3 * 4 + 4) + (4 * 2 + 2)
