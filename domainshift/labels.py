"""Shared label space and dataset-specific label harmonization.

Both datasets are mapped onto the six classes they have in common:

    AK   actinic keratosis                  ISIC: AK    PAD-UFES-20: ACK
    BCC  basal cell carcinoma               ISIC: BCC   PAD-UFES-20: BCC
    MEL  melanoma                           ISIC: MEL   PAD-UFES-20: MEL
    NV   melanocytic nevus                  ISIC: NV    PAD-UFES-20: NEV
    SCC  squamous cell carcinoma            ISIC: SCC   PAD-UFES-20: SCC
    BKL  benign keratosis-like lesion       ISIC: BKL   PAD-UFES-20: SEK

ISIC 2019 also has DF (dermatofibroma) and VASC (vascular lesion); PAD-UFES-20 has
no such class, so those images are dropped from the source domain.
"""
from __future__ import annotations

import re
from typing import Optional

CLASSES = ["AK", "BCC", "MEL", "NV", "SCC", "BKL"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# Original diagnosis code -> shared class
ISIC_TO_SHARED = {"AK": "AK", "BCC": "BCC", "MEL": "MEL", "NV": "NV", "SCC": "SCC", "BKL": "BKL"}
ISIC_DROPPED = ("DF", "VASC", "UNK")
PAD_TO_SHARED = {"ACK": "AK", "BCC": "BCC", "MEL": "MEL", "NEV": "NV", "SCC": "SCC", "SEK": "BKL"}

# Free-text spellings (used for copies of the datasets that ship class-named folders or text labels).
_SYNONYMS = {
    "AK": ["ak", "ack", "actinickeratosis", "actinickeratoses"],
    "BCC": ["bcc", "basalcellcarcinoma"],
    "MEL": ["mel", "melanoma"],
    "NV": ["nv", "nev", "nevus", "nevi", "naevus", "melanocyticnevus", "melanocyticnevi"],
    "SCC": ["scc", "squamouscellcarcinoma"],
    "BKL": ["bkl", "sek", "benignkeratosis", "benignkeratosislikelesion", "benignkeratosislesion",
            "seborrheickeratosis", "pigmentedbenignkeratosis"],
}
_DROP_SYNONYMS = ["df", "dermatofibroma", "vasc", "vascularlesion", "vascularlesions", "unk", "unknown", "none"]
_LOOKUP = {s: c for c, syns in _SYNONYMS.items() for s in syns}
_DROP = set(_DROP_SYNONYMS)


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def normalize_label(text) -> Optional[str]:
    """Map a free-text diagnosis to a shared class name.

    Returns the shared class, ``"DROP"`` for known classes outside the shared space (DF, VASC, UNK),
    or ``None`` if the text is not recognised at all.
    """
    key = _squash(text)
    for k in (key, key[:-1] if key.endswith("s") else key):  # tolerate plural spellings ("... lesions")
        if k in _LOOKUP:
            return _LOOKUP[k]
        if k in _DROP:
            return "DROP"
    return None
