"""The lesion gate: preprocessing, splits, threshold, dataset layouts and a tiny end-to-end training run."""
import base64
import json

import numpy as np
import pytest
from PIL import Image

from domainshift import gate
from domainshift.prepare import _load_resize

SKIN = (205, 150, 130)


def _save(path, array, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, **kw)


def _skin(rng, h=240, w=320, lesion=True, white_background=False):
    img = np.full((h, w, 3), 250 if white_background else 0, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    body = ((xx - w / 2) / (w * (0.3 if white_background else 2))) ** 2 + ((yy - h / 2) / (h * (0.45 if white_background else 2))) ** 2 < 1
    img[body] = np.array(SKIN) + rng.normal(0, 8, 3)
    if lesion:
        spot = ((xx - w * rng.uniform(0.4, 0.6)) / (w * 0.12)) ** 2 + ((yy - h * rng.uniform(0.4, 0.6)) / (h * 0.15)) ** 2 < 1
        img[spot] = (90, 55, 45)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def _object(rng, h=200, w=260):
    img = np.zeros((h, w, 3), dtype=np.uint8) + rng.integers(0, 255, 3).astype(np.uint8)
    for _ in range(6):
        y, x = rng.integers(0, h - 40), rng.integers(0, w - 40)
        img[y:y + 40, x:x + 40] = rng.integers(0, 255, 3)
    return img


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("gate_data")
    rng = np.random.default_rng(0)
    rows = ["img_id,patient_id,diagnostic"]
    for i in range(60):
        name = f"PAT_{i // 2}_{i}_1.png"
        _save(root / "pad" / "imgs_part_1" / name, _skin(rng))
        rows.append(f"{name},PAT_{i // 2},{'NEV' if i % 3 == 0 else 'BCC'}")
    (root / "pad" / "metadata.csv").write_text("\n".join(rows))
    rows = ["isic_id,image_type,lesion_id,diagnosis_3"]
    for i in range(40):
        for kind, suffix in (("clinical: close-up", "c"), ("dermoscopic", "d")):
            _save(root / "milk" / "images" / f"ISIC_{i}{suffix}.jpg", _skin(rng))
            rows.append(f"ISIC_{i}{suffix},{kind},IL_{i},{'Nevus' if i % 4 == 0 else 'Melanoma'}")
    (root / "milk" / "milk10k.csv").write_text("\n".join(rows))
    rows = [",id,irregularities,imageName"]
    for i in range(40):
        _save(root / "hands" / "Hands" / "Hands" / f"Hand_{i}.jpg", _skin(rng, lesion=False, white_background=True))
        rows.append(f"{i},{i // 4},{1 if i == 5 else 0},Hand_{i}.jpg")
    (root / "hands" / "HandInfo.csv").write_text("\n".join(rows))
    for i in range(30):
        _save(root / "faces" / f"face_{i}.jpg", _skin(rng, 224, 224, lesion=False, white_background=True))
    for i in range(60):
        _save(root / "coco" / "val2017" / f"{i:012d}.jpg", _object(rng))
    for i in range(10):
        _save(root / "imagenette" / "val" / "n0" / f"{i}.JPEG", _object(rng), format="JPEG")
        _save(root / "flowers" / "daisy" / f"{i}.jpg", _object(rng))
    return root


def test_preprocessing_equals_the_classifier_cache(tmp_path):
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 255, (300, 420, 3), dtype=np.uint8)
    for name, kw in (("a.png", {}), ("b.jpg", {"quality": 92})):
        _save(tmp_path / name, photo, **kw)
        expected = _load_resize((str(tmp_path / name), gate.SIZE))
        assert np.array_equal(gate.load_square(gate.Item(str(tmp_path / name), 1, "pad", "g")), expected)
    data = (tmp_path / "a.png").read_bytes()  # FairFace gives encoded bytes
    assert np.array_equal(gate.load_square(gate.Item(data, 0, "face", "g")), _load_resize((str(tmp_path / "a.png"), gate.SIZE)))


def test_skin_patches_avoid_the_white_background():
    img = Image.fromarray(_skin(np.random.default_rng(2), lesion=False, white_background=True))
    for seed in range(20):
        x0, y0, x1, y1 = gate.skin_patch_box(img, seed)
        crop = np.asarray(img.crop((round(x0 * img.width), round(y0 * img.height), round(x1 * img.width),
                                    round(y1 * img.height))))
        assert (crop.min(axis=2) > 200).mean() < 0.1


def test_every_dataset_layout_is_read_and_groups_stay_together(data):
    items = (gate.collect_pad(data / "pad") + gate.collect_milk(data / "milk")
             + gate.collect_hands(data / "hands", 30, 30, 0) + gate.collect_faces(data / "faces", 20, 20, 0)
             + gate.collect_folder(data / "coco", "object", 0, 0)
             + gate.collect_folder(data / "flowers", "flowers", 0, 0, test_only=True))
    gate.assign_splits(items)
    by_source = {}
    for it in items:
        by_source.setdefault(it.source, []).append(it)
    assert len(by_source["pad"]) == 60 and len(by_source["milk_clinical"]) == 40 == len(by_source["milk_dermoscopy"])
    assert len(by_source["skin_patch"]) == 20 * 4 + 10 * 2  # corners of nevus photos only
    assert all("Hand_5.jpg" not in it.src for it in by_source["hand"])  # irregular hands are left out
    parts = {}
    for it in items:
        parts.setdefault(it.group, set()).add(it.split)
    assert all(len(p) == 1 for p in parts.values())
    assert all(it.split == "test" for it in by_source["flowers"])
    assert {it.label for it in by_source["pad"]} == {1} and {it.label for it in by_source["hand_patch"]} == {0}


def test_threshold_accepts_99_percent_of_every_lesion_source():
    rng = np.random.default_rng(3)
    probs = {"pad": rng.uniform(0.2, 1.0, 400), "milk_clinical": rng.uniform(0.6, 1.0, 1000)}
    t = gate.choose_threshold(probs)
    assert all((p >= t).mean() >= 0.99 for p in probs.values()) and t < 0.3
    assert gate.choose_threshold({"pad": np.full(10, 0.99)}) == gate.MAX_THRESHOLD  # never above 0.5


def test_sampling_gives_half_of_every_batch_to_lesions(data):
    items = gate.collect_pad(data / "pad") + gate.collect_folder(data / "coco", "object", 0, 0)
    w = gate.sample_weights(items)
    lesion = np.array([it.label for it in items]) == 1
    assert float(w[lesion].sum()) == pytest.approx(0.5) and float(w[~lesion].sum()) == pytest.approx(0.5)


def test_preflight_exports_an_untrained_gate(capsys):
    gate.preflight(pretrained=False)
    assert "can train and export" in capsys.readouterr().out


def test_gate_trains_tests_and_exports(data, tmp_path):
    out = tmp_path / "gate_out"
    gate.main(["--pad", str(data / "pad"), "--milk", str(data / "milk"), "--hands", str(data / "hands"),
               "--faces", str(data / "faces"), "--coco", str(data / "coco"),
               "--imagenette", str(data / "imagenette" / "val"), "--flowers", str(data / "flowers"),
               "--out", str(out), "--no_pretrained", "--epochs", "2", "--samples_per_epoch", "128",
               "--batch_size", "32", "--workers", "1", "--hands_whole", "30", "--hand_patches", "30",
               "--faces_whole", "20", "--face_patches", "20"])
    info = json.loads((out / "gate_info.json").read_text())
    report = json.loads((out / "gate_report.json").read_text())
    parity = json.loads((out / "gate_parity.json").read_text())
    assert not (out / "unchecked_gate.onnx").exists()
    assert 0 <= info["threshold"] <= gate.MAX_THRESHOLD and info["onnx_sha256"] == parity["onnx_sha256"]
    assert set(report["summary"]) == {"lesion_accepted", "healthy_skin_rejected", "objects_rejected", "unseen_rejected"}
    import onnxruntime as ort
    session = ort.InferenceSession(str(out / "gate.onnx"), providers=["CPUExecutionProvider"])
    pixels = np.frombuffer(base64.b64decode(parity["pixels_base64"]), np.uint8).reshape(1, 256, 256, 3)
    got = session.run(["lesion_probability"], {"pixels": pixels})[0]
    assert got.shape == (1, 1) and got[0, 0] == pytest.approx(parity["probability"], abs=1e-6)
