"""Experiment protocol versions.

``pipeline.py`` reuses a finished run only if it was made by the current version of its recipe. A run made by an older
version is moved to ``<runs_dir>/_superseded/`` (never deleted) and trained again. ``report.py`` and the written report
warn when outdated runs are still present. Bump a number whenever a code change alters what a run computes.

History
    1  first full Colab run
    2  smartphone_aug : the whole black dermoscope surround is removed (before: only the part with r > 0.85)
       dann           : source and target images get the same (reflection) padding (before: black fill for the source
                        only, an artificial cue the domain discriminator could use)
       finetune       : every epoch makes at least one pass over the labelled images (before: always 10 steps, which
                        under-trained 'all'); runs that start from the smartphone_aug model follow its new version
"""
from __future__ import annotations


def protocol_version(method: str, *, subset_size=None, init_name=None) -> int:
    """Current protocol version of a run (``method`` as in ``train.py``)."""
    if method == "baseline":
        return 1
    if method in ("smartphone_aug", "dann"):
        return 2
    if method == "finetune":
        # with fewer than 640 labelled images (k <= 50) the step budget is unchanged, so those runs stay valid
        return 2 if str(subset_size) == "all" or init_name == "smartphone_aug" else 1
    raise ValueError(f"unknown method {method!r}")


def run_version(cfg: dict) -> int:
    """Version a finished run was made with (runs of version 1 did not record it)."""
    return int(cfg.get("protocol", 1))


def required_version(cfg: dict) -> int:
    return protocol_version(cfg["method"], subset_size=cfg.get("subset_size"), init_name=cfg.get("init_name"))


def is_outdated(cfg: dict) -> bool:
    return run_version(cfg) < required_version(cfg)
