"""Opt-in diag: gridref.hem_in_frame per template in .cache/aop_diag_id, with the labels on the picture's bottom rows.
Run: .venv/bin/pytest -q -s -k hem_diag tests/test_zz_hem_diag.py"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
IDS = Path(__file__).resolve().parents[1] / ".cache" / "aop_diag_id"


@pytest.mark.skipif(not IDS.is_file(), reason="no diag ids")
def test_hem_diag():
    from fullprint import gridref
    from fullprint.layers import NAMES
    for tid in IDS.read_text().split():
        f = ROOT / tid / "labels.png"
        if not f.is_file():
            continue
        lab = np.asarray(Image.open(f).convert("L"), np.int32)
        v, n = np.unique(lab[-3:], return_counts=True)
        bottom = {("none" if i == 0 else NAMES[i - 1]): int(c) for i, c in zip(v, n)}
        print(tid, "hem_in_frame", gridref.hem_in_frame(lab), bottom)
