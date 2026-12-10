"""Opt-in diag: seamlines.far_lines (a piece / piece border 15-40 px beside its traced stitches) per template in
.cache/aop_diag_id, and on each labels_history map of the LAST id (the map before the agent's fixes).
Run: .venv/bin/pytest -q -s -k far_diag tests/test_zz_far_diag.py"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
IDS = Path(__file__).resolve().parents[1] / ".cache" / "aop_diag_id"


def _report(name, lab, lines):
    from fullprint import seamlines
    from fullprint.layers import NAMES
    m = seamlines.far_lines(lab, lines)
    n, cc = cv2.connectedComponents(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)))
    parts = []
    for i in range(1, n):
        comp = (cc == i) & m
        if not comp.any():
            continue
        ys, xs = np.nonzero(comp)
        names = sorted({NAMES[v - 1] for v in np.unique(lab[cv2.dilate(comp.astype(np.uint8), np.ones((3, 3)))
                                                            > 0]) if v})
        parts.append((int(comp.sum()), "/".join(names), [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
    print(name, int(m.sum()), sorted(parts, reverse=True)[:6])


@pytest.mark.skipif(not IDS.is_file(), reason="no diag ids")
def test_far_diag():
    ids = IDS.read_text().split()
    for tid in ids:
        d = ROOT / tid
        if not (d / "seamlines.png").is_file() or not (d / "labels.png").is_file():
            continue
        lab = np.asarray(Image.open(d / "labels.png"))
        lines = np.asarray(Image.open(d / "seamlines.png").convert("L"))[:lab.shape[0], :lab.shape[1]]
        _report(tid, lab, lines)
        if tid == ids[-1]:
            for f in sorted((d / "labels_history").glob("*.png")):
                _report(f"  {f.stem}", np.asarray(Image.open(f)), lines)
