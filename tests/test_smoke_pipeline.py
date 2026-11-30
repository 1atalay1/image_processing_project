"""End-to-end runs on synthetic data (tiny, CPU, no pretrained weights): every stage must execute and produce its outputs."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def sh(*args):
    res = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    assert res.returncode == 0, f"{args}\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
    return res.stdout


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    sh("scripts/make_synthetic_data.py", "--out", tmp / "raw", "--n_isic", 360, "--n_pad", 150, "--size", 96)
    out = sh("-m", "domainshift.prepare", "--isic_root", tmp / "raw" / "isic2019", "--pad_root", tmp / "raw" / "pad",
             "--out_dir", tmp / "prep", "--cache_size", 72, "--n_folds", 3, "--workers", 2)
    assert "dropping" in out and (tmp / "prep" / "isic_manifest.csv").exists() and (tmp / "prep" / "pad_72.npy").exists()
    return tmp / "prep"


class _Stop(Exception):
    pass


def test_finetune_budget_dann_padding_and_deployment_split(prep, tmp_path, monkeypatch):
    """Looks at what train.py hands to the training loop, without training."""
    import domainshift.train as train_module
    from domainshift.engine import save_model
    from domainshift.models import Classifier

    ckpt = tmp_path / "init.pt"
    save_model(Classifier("resnet18", 6, pretrained=False), ckpt, {"arch": "resnet18", "num_classes": 6, "img_size": 64})
    seen = {}

    def fake_fit(model, train, aug_train, cfg, out_dir, **kw):
        seen.update(n=len(train), spe=cfg.steps_per_epoch, aug=aug_train, target=kw.get("aug_target"),
                    monitors=sorted(kw.get("monitors") or {}))
        raise _Stop

    monkeypatch.setattr(train_module, "fit", fake_fit)

    def call(*extra):
        with pytest.raises(_Stop):
            train_module.main([str(a) for a in ("--prep_dir", prep, "--arch", "resnet18", "--no_pretrained",
                                                "--img_size", 64, "--out_dir", tmp_path / f"run{len(extra)}_{extra[-1]}",
                                                *extra)])

    call("--method", "finetune", "--init_ckpt", ckpt, "--fold", 0, "--batch_size", 4, "--subset_size", "5")
    assert seen["n"] <= 30 and seen["spe"] == 10
    call("--method", "finetune", "--init_ckpt", ckpt, "--fold", 0, "--batch_size", 4, "--subset_size", "all")
    assert seen["spe"] == -(-seen["n"] // 4) > 10  # at least one pass over all labeled images per epoch
    call("--method", "finetune", "--init_ckpt", ckpt, "--batch_size", 4, "--subset_size", "all", "--fold", -1)
    assert seen["n"] == 150 and seen["monitors"] == []  # deployment: every patient, no held-out target data
    call("--method", "dann", "--batch_size", 32, "--fold", 1)
    assert seen["aug"].pad == seen["target"].pad == "reflection"  # the same padding for both domains


def test_full_pipeline_on_synthetic_data(prep, tmp_path):
    runs = tmp_path / "runs"
    common = ["--prep_dir", prep, "--runs_dir", runs, "--arch", "resnet18", "--img_size", 64, "--no_pretrained",
              "--batch_size", 32, "--num_workers", 0, "--seeds", 0, "--folds", 0, 1, "--epochs", 3,
              "--ft_sizes", 5, "all", "--ft_epochs", 3, "--n_boot", 100]
    sh("-m", "domainshift.pipeline", *common)
    for f in [runs / "seed0" / "baseline" / "model.pt", runs / "seed0" / "smartphone_aug" / "preds_pad_all.npz",
              runs / "seed0" / "ft_baseline_k5_fold1" / "preds_pad_fold1.npz", runs / "seed0" / "dann_fold0" / "history.csv",
              runs / "report" / "results.md", runs / "report" / "table_methods.csv", runs / "report" / "fig_methods.png",
              runs / "report" / "fig_domain_gap_baseline.png", runs / "report" / "dataset_summary.json",
              runs / "report" / "splits_pad.csv", runs / "gradcam" / "cam_summary.csv",
              runs / "gradcam" / "cam_summary_by_correct.csv", runs / "gradcam" / "examples_pad.png",
              runs / "features" / "fig_tsne_domains.png", runs / "report" / "REPORT.md"]:
        assert f.exists(), f"missing {f}"
    assert "Groups present in more than one partition: **0**" in (runs / "report" / "results.md").read_text("utf-8")
    meta = json.loads((runs / "gradcam" / "cam_meta.json").read_text())
    assert meta["pad_folds"] == [0, 1] and any(m.startswith("ft_smartphone_aug") for m in meta["models"])
    report = (runs / "report" / "REPORT.md").read_text("utf-8")
    assert "## 9. Reproducibility" in report and "Preliminary version" not in report and "nan%" not in report
    body, refs = report.split("\n## References\n")
    cited = [int(n) for group in re.findall(r"\[(\d{1,2}(?:, \d{1,2})*)\]", body) for n in group.split(", ")]
    numbers = [int(n) for n in re.findall(r"^\[(\d+)\] ", refs, re.M)]
    assert numbers == list(range(1, len(numbers) + 1)) == list(dict.fromkeys(cited))  # all cited, in order of first use
    pairs = pd.read_csv(runs / "report" / "table_pairwise.csv")
    assert set(zip(pairs.run_a, pairs.run_b)) == {
        (f"ft_{i}_k{k}", "smartphone_aug") for i in ("baseline", "smartphone_aug") for k in ("5", "all")} | {
        (f"ft_smartphone_aug_k{k}", f"ft_baseline_k{k}") for k in ("5", "all")}
    assert "### Paired comparisons between methods" in (runs / "report" / "results.md").read_text("utf-8")

    # several seeds and a one-seed λ check: copy seed 0 to seed 1 and DANN to a λ run, then rebuild the report
    multi = tmp_path / "multi"
    shutil.copytree(runs, multi, ignore=shutil.ignore_patterns("*.pt", "report"))
    shutil.copytree(multi / "seed0", multi / "seed1")
    for d in sorted((multi / "seed0").glob("dann_fold*")):
        shutil.copytree(d, d.with_name(d.name.replace("dann_", "dann_l0.1_")))
    for path in multi.glob("seed*/*/config.json"):
        cfg = json.loads(path.read_text())
        cfg["seed"] = int(path.parent.parent.name.removeprefix("seed"))
        if path.parent.name.startswith("dann_l0.1_"):
            cfg.update(name="dann_l0.1", dann_lambda=0.1)
        path.write_text(json.dumps(cfg))
    sh("-m", "domainshift.report", "--runs_dir", multi, "--prep_dir", prep, "--n_boot", 50)
    sh("-m", "domainshift.writeup", "--runs_dir", multi)
    text = (multi / "report" / "REPORT.md").read_text("utf-8")
    for part in ("training seed(s): 0, 1.", "repeated with 2 seeds (0 and 1)", "2 training seeds.", "± 0.000",
                 "DANN (λ = 0.1)", "the second one with seed 0 only", "seed-0 models", "--dann_tag _l0.1 --seeds 0"):
        assert part in text, part
    assert "| DANN (λ = 0.1) |" not in text.split("### 4.2")[1].split("### 4.3")[0]  # not a method of its own
    assert len(pd.read_csv(multi / "report" / "table_per_seed.csv")) == 2 * len(pd.read_csv(
        runs / "report" / "table_methods.csv")) + 1
    check = pd.read_csv(multi / "report" / "table_pairwise.csv").set_index(["run_a", "run_b"]).loc[("dann_l0.1", "dann")]
    assert check.d_ba == 0 and str(check.seeds) == "0"  # a copy of DANN, compared on seed 0 only

    # standalone evaluation script: writes next to the run, never over the run's own prediction files
    before = (runs / "seed0" / "baseline" / "preds_isic_test.npz").read_bytes()
    out = sh("-m", "domainshift.evaluate", "--ckpt", runs / "seed0" / "baseline" / "model.pt", "--prep_dir", prep,
             "--domain", "isic", "--split", "test", "--n_boot", 50)
    assert "balanced acc" in out and (runs / "seed0" / "baseline" / "eval" / "eval_isic_test.json").exists()
    assert (runs / "seed0" / "baseline" / "preds_isic_test.npz").read_bytes() == before

    # deployment model and mobile export
    sh("-m", "domainshift.pipeline", *common, "--stages", "deploy", "export", "writeup")
    cfg = json.loads((runs / "deploy" / "model" / "config.json").read_text())
    assert cfg["deploy"] and cfg["fold"] == -1 and cfg["name"].startswith("deploy_ft_")
    bundle = runs / "deploy" / "mobile_model"
    info = json.loads((bundle / "model_info.json").read_text())
    assert (bundle / "skin_lesion.onnx").exists() and (bundle / "parity.json").exists()
    assert not info["placeholder"] and info["input"]["shape"] == [1, 72, 72, 3] and info["evaluation"]["recall"]["MEL"] >= 0
    assert "Deployed recipe" in (runs / "report" / "REPORT.md").read_text("utf-8")

    # re-running is a no-op (resumable)
    again = sh("-m", "domainshift.pipeline", *common, "--stages", "baseline", "aug", "finetune", "dann")
    assert again.count("[skip]") == 2 + 2 * 2 * 2 + 2 and "[plan]" not in again

    # a run from an older protocol is re-trained and the old one is kept
    path = runs / "seed0" / "ft_baseline_kall_fold0" / "config.json"
    old = json.loads(path.read_text())
    del old["protocol"]
    path.write_text(json.dumps(old))
    plan = sh("-m", "domainshift.pipeline", *common, "--stages", "finetune", "--dry_run")
    assert "seed0/ft_baseline_kall_fold0: re-train" in plan and "1 to re-train" in plan
    assert not (runs / "_superseded").exists()  # a dry run changes nothing
    sh("-m", "domainshift.pipeline", *common, "--stages", "finetune")
    assert (runs / "_superseded" / "seed0" / "ft_baseline_kall_fold0__protocol1" / "model.pt").exists()
    assert json.loads(path.read_text())["protocol"] == 2
