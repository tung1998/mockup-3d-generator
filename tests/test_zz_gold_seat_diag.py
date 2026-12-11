"""Opt-in diag: on the gold set (labels_person.png), how far the person's armhole borders (F|L, F|R) sit from the
Codex traced seam line and from that line seated on the photo's groove (seamlines.seat) with several search radii /
depths. Read-only. Runs when .cache/aop_gold_split exists:
.venv/bin/pytest -q -s -k gold_seat tests/test_zz_gold_seat_diag.py"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
FLAG = Path(__file__).resolve().parents[1] / ".cache" / "aop_gold_split"


def _pair(lab, a, b):
    e = np.zeros(lab.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        u, v = lab[: lab.shape[0] - dy, : lab.shape[1] - dx], lab[dy:, dx:]
        e[: lab.shape[0] - dy, : lab.shape[1] - dx] |= ((u == a) & (v == b)) | ((u == b) & (v == a))
    return e


def _d(e, mid):
    if not e.any() or not mid.any():
        return None
    d = cv2.distanceTransform((~mid).astype(np.uint8), cv2.DIST_L2, 3)[e]
    d = d[d < 25]
    return (round(float(d.mean()), 1), round(float(np.percentile(d, 90)), 1), round(float((d <= 3).mean()), 2)) \
        if len(d) else None


@pytest.mark.skipif(not FLAG.is_file() or not ROOT.is_dir(), reason="opt-in")
def test_gold_seat():
    from fullprint import seamlines
    from fullprint.layers import NAMES
    for d in sorted(ROOT.iterdir()):
        if not (d / "labels_person.png").is_file() or not (d / "seamlines.png").is_file():
            continue
        P = np.asarray(Image.open(d / "labels_person.png"))
        P = P[..., 0] if P.ndim == 3 else P
        B = np.asarray(Image.open(d / "labels_built.png"))
        B = B[..., 0] if B.ndim == 3 else B
        photo = np.asarray(Image.open(d / "white.png").convert("RGB"))
        lines = np.asarray(Image.open(d / "seamlines.png").convert("L"))[:P.shape[0], :P.shape[1]]
        F = NAMES.index("F") + 1
        for side in ("L", "R"):
            s = NAMES.index(side) + 1
            ep, eb = _pair(P, F, s), _pair(B, F, s)
            row = {"built": _d(ep, eb)}
            row["codex"] = _d(ep, seamlines.judged_lines(P, lines))
            for r, dep in ((8, 15.0), (14, 15.0), (14, 8.0), (14, 5.0)):
                seamlines.SEAT_R, seamlines.SEAT_DEPTH = r, dep
                row[f"seat{r}/{dep:g}"] = _d(ep, seamlines.judged_lines(P, seamlines.seat(lines, photo)))
            seamlines.SEAT_R, seamlines.SEAT_DEPTH = 8, 15.0
            print(d.name, f"F|{side}", row)
