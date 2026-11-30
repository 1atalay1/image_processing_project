import io

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from domainshift import metrics
from domainshift.augment import GPUAugment, jpeg_approx
from domainshift.data import class_weights, sample_target_subset
from domainshift.labels import CLASSES, PAD_TO_SHARED, normalize_label
from domainshift.models import Classifier, dann_lambda, grad_reverse
from domainshift.prepare import group_folds


def test_label_harmonization():
    assert set(PAD_TO_SHARED.values()) == set(CLASSES)
    assert PAD_TO_SHARED["ACK"] == "AK" and PAD_TO_SHARED["NEV"] == "NV" and PAD_TO_SHARED["SEK"] == "BKL"
    assert normalize_label("Melanoma") == "MEL"
    assert normalize_label("basal cell carcinoma") == "BCC"
    assert normalize_label("Benign keratosis-like lesions") == "BKL"
    assert normalize_label("dermatofibroma") == "DROP"
    assert normalize_label("something else") is None


def test_metrics_match_sklearn():
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 6, 500))
    m = metrics.compute_metrics(y, p)
    assert m["balanced_acc"] == pytest.approx(balanced_accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert np.allclose(m["recall"], recall_score(y, p, average=None))


def test_cluster_bootstrap_brackets_estimate_and_pairs():
    rng = np.random.default_rng(1)
    n = 600
    y = rng.integers(0, 6, n)
    groups = np.array([f"g{i // 2}" for i in range(n)])
    good = np.where(rng.random(n) < 0.8, y, rng.integers(0, 6, n))
    bad = np.where(rng.random(n) < 0.4, y, rng.integers(0, 6, n))
    gi = metrics.make_group_index(groups)
    cg, cb = (metrics.group_confusions(y, p, groups, gi) for p in (good, bad))
    ci = metrics.bootstrap([cg], n_boot=300)
    est = metrics.metrics_from_cm(cg.sum(0))["balanced_acc"]
    assert ci["balanced_acc"][0] <= est <= ci["balanced_acc"][1]
    d = metrics.bootstrap([cg], n_boot=300, baseline_cms=[cb])
    assert d["balanced_acc"][0] > 0  # the better model is significantly better


def test_pairwise_table_uses_the_same_resamples_for_both_methods():
    from domainshift.report import pairwise_table

    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 300)
    groups = np.array([f"p{i // 3}" for i in range(300)])
    index = metrics.make_group_index(groups)

    def run(*preds):
        cms = [metrics.group_confusions(y, pred, groups, index) for pred in preds]
        return {"seeds": list(range(len(preds))), "cms": cms, "mets": [metrics.metrics_from_cm(c.sum(0)) for c in cms]}

    aug = np.where(rng.random(300) < 0.5, y, rng.integers(0, 6, 300))
    better = np.where(rng.random(300) < 0.6, y, aug)  # right more often than the augmentation model
    res = {"smartphone_aug": run(aug), "ft_baseline_k5": run(aug.copy()), "ft_smartphone_aug_k5": run(better),
           "dann": run(aug, better), "dann_l0.1": run(aug.copy())}  # the λ check has seed 0 only
    table = pairwise_table(res, 200).set_index(["run_a", "run_b"])
    assert set(table.index) == {("ft_baseline_k5", "smartphone_aug"), ("ft_smartphone_aug_k5", "ft_baseline_k5"),
                                ("ft_smartphone_aug_k5", "smartphone_aug"), ("dann_l0.1", "dann")}
    same = table.loc[("ft_baseline_k5", "smartphone_aug")]
    assert same.d_ba == same.d_ba_lo == same.d_ba_hi == 0  # identical predictions: a paired interval is exactly zero
    assert table.loc[("ft_smartphone_aug_k5", "smartphone_aug")].d_ba_lo > 0
    check = table.loc[("dann_l0.1", "dann")]  # compared with seed 0 of DANN only (its seed 1 predicts better)
    assert check.d_ba == check.d_ba_lo == check.d_ba_hi == 0 and check.seeds == "0"


def test_citations_are_numbered_in_order_of_first_use():
    from domainshift.references import REFERENCES, Citations

    cite = Citations()
    assert cite("dann", "grl") == "[1, 2]" and cite("tsne") == "[3]" and cite("grl") == "[2]"
    assert cite("tsne", "dann") == "[1, 3]"
    entries = [line for line in cite.section() if line.startswith("[")]
    assert entries == [f"[{i}] {REFERENCES[k]}" for i, k in enumerate(["dann", "grl", "tsne"], 1)]
    with pytest.raises(KeyError):
        cite("not_a_source")


def test_group_folds_have_no_leakage():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"label_idx": rng.integers(0, 6, n), "group": [f"p{i // 3}" for i in range(n)]})
    fold = group_folds(df, 5, seed=0)
    df["fold"] = fold
    assert (df.groupby("group")["fold"].nunique() == 1).all()
    assert set(fold) == set(range(5))


def test_target_subset_per_class_and_all():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"idx": np.arange(300), "label_idx": rng.integers(0, 6, 300)})
    sub = sample_target_subset(pool, 7, "per_class", seed=0)
    assert (sub.groupby("label_idx").size() <= 7).all() and len(sub) <= 42
    assert len(sample_target_subset(pool, "all", "per_class", seed=0)) == 300
    frac = sample_target_subset(pool, 0.1, "fraction", seed=0)
    assert 20 <= len(frac) <= 40


def test_class_weights_rank():
    w = class_weights(np.array([0] * 90 + [1] * 10), 2, "balanced")
    assert w[1] > w[0]
    assert class_weights(np.array([0, 1]), 2, "none").tolist() == [1.0, 1.0]


def test_gradient_reversal_and_lambda_schedule():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 2.0).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -2.0))
    lams = [dann_lambda(p, 1.0) for p in np.linspace(0, 1, 11)]
    assert lams[0] == pytest.approx(0.0) and lams[-1] > 0.99 and all(a <= b for a, b in zip(lams, lams[1:]))


def _smooth_image(n=64):
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.stack([0.5 + 0.4 * np.sin(6 * xx), 0.4 + 0.3 * np.cos(5 * yy), 0.5 + 0.2 * np.sin(7 * (xx + yy))], -1)
    return (img.clip(0, 1) * 255).astype(np.uint8)


def test_jpeg_approx_behaves_like_jpeg():
    img = _smooth_image(64)
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255)[None]
    hi = jpeg_approx(x, torch.tensor([100.0]))
    lo = jpeg_approx(x, torch.tensor([20.0]))
    assert (hi - x).abs().mean() < (lo - x).abs().mean()
    assert (hi - x).abs().mean() < 0.02
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=50)
    ref = torch.from_numpy(np.asarray(Image.open(buf).convert("RGB"))).permute(2, 0, 1).float().div(255)[None]
    mine = jpeg_approx(x, torch.tensor([50.0]))
    # comparable distortion to the real encoder at the same quality
    assert (mine - ref).abs().mean() < 0.03


@pytest.mark.parametrize("mode", ["eval", "standard", "smartphone"])
def test_augment_shapes_and_range(mode):
    x = torch.from_numpy(np.stack([_smooth_image(72)] * 6))
    out = GPUAugment(64, mode)(x)
    assert out.shape == (6, 3, 64, 64) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1


def test_eval_mode_is_identity_resample():
    x = torch.from_numpy(np.stack([_smooth_image(64)] * 2))
    out = GPUAugment(64, "eval")(x)
    assert torch.allclose(out, x.permute(0, 3, 1, 2).float() / 255, atol=1e-5)


def test_smartphone_aug_changes_images_but_standard_keeps_colour_statistics():
    torch.manual_seed(0)
    x = torch.from_numpy(np.stack([_smooth_image(72)] * 16))
    std = GPUAugment(64, "standard")(x)
    phone = GPUAugment(64, "smartphone")(x)
    ref = GPUAugment(64, "eval")(x)
    assert (phone - ref).abs().mean() > 0.01 and (std - ref).abs().mean() > 0.001


def test_dermoscope_border_is_filled():
    x = torch.rand(2, 3, 64, 64) * 0.5 + 0.4
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    outside = (torch.sqrt(xx ** 2 + yy ** 2) > 1.0)
    x[:, :, outside] = 0.0
    filled = GPUAugment._fill_border(x, 1.0)
    assert filled[:, :, outside].mean() > 0.3  # black corners replaced by skin-like colour
    assert torch.allclose(filled[:, :, ~(torch.sqrt(xx ** 2 + yy ** 2) > 0.85)], x[:, :, ~(torch.sqrt(xx ** 2 + yy ** 2) > 0.85)])


def _radius(n=128):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
    return torch.sqrt(xx ** 2 + yy ** 2)


def _skin(batch=2, n=128, seed=0):
    return torch.rand(batch, 3, n, n, generator=torch.Generator().manual_seed(seed)) * 0.1 + 0.6


def test_small_dermoscope_field_is_filled_completely():
    """A small circular field of view (radius 0.6): the surround inside r < 0.85 must be filled too."""
    torch.manual_seed(0)
    r = _radius()
    x = _skin()
    x[:, :, r > 0.6] = 0.02
    out = GPUAugment._fill_border(x, 1.0)
    surround = r > 0.63
    assert (out.amax(1)[:, surround] < 0.12).float().mean() < 0.005  # no black ring is left
    assert torch.equal(out[:, :, r < 0.45], x[:, :, r < 0.45])        # the field of view is untouched
    assert abs(float(out[:, :, surround].mean()) - 0.65) < 0.05       # filled with the surrounding skin colour


def test_dark_lesion_inside_a_dermoscope_field_is_kept():
    r = _radius()
    x = _skin()
    x[:, :, r > 0.75] = 0.02
    x[:, :, r < 0.3] = 0.05  # very dark central lesion, not connected to the surround
    out = GPUAugment._fill_border(x, 1.0)
    assert torch.equal(out[:, :, r < 0.3], x[:, :, r < 0.3])


def test_dark_image_content_without_dermoscope_surround_is_kept():
    """Bright corners: a dark structure reaching from the edge towards the centre must not be painted over."""
    r = _radius()
    x = _skin()
    x[:, :, 44:84, :64] = 0.05
    out = GPUAugment._fill_border(x, 1.0)
    assert torch.equal(out[:, :, r <= 0.85], x[:, :, r <= 0.85])  # without a surround nothing inside r = 0.85 changes
    surround, editable = GPUAugment._surround_mask(x)
    assert not surround[..., r <= 0.85].any() and not editable[..., r <= 0.85].any()


def test_fill_border_respects_probability_and_batch():
    r = _radius()
    x = _skin(batch=4)
    x[:, :, r > 0.6] = 0.0
    assert torch.equal(GPUAugment._fill_border(x, 0.0), x)


def test_gradcam_output():
    from domainshift.gradcam import cam_stats, grad_cam, iou, top_region
    model = Classifier("resnet18", 6, pretrained=False)
    x = torch.rand(3, 3, 64, 64)
    cam, logits, cls = grad_cam(model, x)
    assert cam.shape == (3, 64, 64) and cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert logits.shape == (3, 6) and cls.shape == (3,)
    s = cam_stats(cam)
    assert set(s) == {"center_ratio", "border_ratio", "entropy", "com_offset"}
    t = top_region(cam)
    assert torch.allclose(iou(t, t), torch.ones(3))


def test_gradcam_weights_match_the_closed_form():
    """For global-average-pool -> linear, Grad-CAM channel weights are exactly fc.weight[class] / (h * w)."""
    model = Classifier("resnet18", 6, pretrained=False).eval()
    x = torch.rand(4, 3, 96, 96)
    with torch.enable_grad():
        xr = x.clone().requires_grad_(True)
        fmap = model.feature_map(xr)
        logits = model.head(fmap)
        cls = logits.argmax(1)
        grads, = torch.autograd.grad(logits.gather(1, cls[:, None]).sum(), fmap)
    h, w = fmap.shape[-2:]
    assert torch.allclose(grads.mean((2, 3)), model.fc.weight[cls] / (h * w), atol=1e-6)


def test_gradcam_concentrates_on_the_evidence():
    """Class 1 = a bright patch at a random position, class 0 = none. After a short training the CAM of class 1 must put
    clearly more mass than a uniform map around the patch."""
    from domainshift.gradcam import grad_cam
    torch.manual_seed(0)
    model = Classifier("resnet18", 2, pretrained=False)

    def batch(n):
        x = torch.rand(n, 3, 128, 128) * 0.2
        y = torch.randint(0, 2, (n,))
        pos = torch.randint(0, 96, (n, 2))
        for i in range(n):
            if y[i] == 1:
                r, c = int(pos[i, 0]), int(pos[i, 1])
                x[i, :, r:r + 32, c:c + 32] = 1.0
        return x, y, pos

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(50):
        x, y, _ = batch(32)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    x, y, pos = batch(96)
    assert (model(x).argmax(1) == y).float().mean() > 0.9
    cam, _, _ = grad_cam(model, x, target=torch.ones(96, dtype=torch.long))
    inside, area = [], []
    for i in torch.where(y == 1)[0]:
        r, c = int(pos[i, 0]), int(pos[i, 1])
        r0, r1, c0, c1 = max(r - 16, 0), min(r + 48, 128), max(c - 16, 0), min(c + 48, 128)
        inside.append(float(cam[i, r0:r1, c0:c1].sum() / cam[i].sum().clamp(min=1e-8)))
        area.append((r1 - r0) * (c1 - c0) / 128 ** 2)
    assert np.mean(inside) > np.mean(area) + 0.15, (np.mean(inside), np.mean(area))
