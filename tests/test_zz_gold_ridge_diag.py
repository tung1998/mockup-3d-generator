"""Opt-in diag: at F|L and F|R borders, the share of border px with a brightness step-down a few px into the sleeve
(a bright seam-allowance ridge between the border and the real seam), built vs person maps on the gold set and the
current maps of other templates. Runs when .cache/aop_gold_split exists:
.venv/bin/pytest -q -s -k gold_ridge tests/test_zz_gold_ridge_diag.py"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
FLAG = Path(__file__).resolve().parents[1] / ".cache" / "aop_gold_split"


def _l(p):
    a = np.asarray(Image.open(p))
    return a[..., 0] if a.ndim == 3 else a


def ridge_share(lab, L, f, s, near=(4, 14), drop=6.0):
    """Border px of piece f touching sleeve s where, walking into the sleeve along the normal, the lightness stays
    >= its value at the border up to t and then drops by `drop` within 3 px, for t in `near`."""
    F = (lab == f).astype(np.uint8)
    S = (lab == s)
    e = (cv2.dilate(F, np.ones((3, 3), np.uint8)) > 0) & S
    if e.sum() < 30:
        return None
    sd = cv2.distanceTransform(F ^ 1, cv2.DIST_L2, 3) - cv2.distanceTransform(F, cv2.DIST_L2, 3)
    g = cv2.GaussianBlur(sd, (0, 0), 3)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    ys, xs = np.nonzero(e)
    n = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-6
    nx, ny = gx[ys, xs] / n, gy[ys, xs] / n  # toward the sleeve (away from F)
    t = np.arange(0, near[1] + 4, dtype=np.float32)
    X = (xs[:, None] + t[None] * nx[:, None]).astype(np.float32)
    Y = (ys[:, None] + t[None] * ny[:, None]).astype(np.float32)
    Ls = cv2.GaussianBlur(L, (0, 0), 1.0)
    p = cv2.remap(Ls, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    hit = np.zeros(len(xs), bool)
    for k in range(near[0], near[1] + 1):
        flat = p[:, :k + 1].min(1) >= p[:, 0] - 2
        step = p[:, k] - p[:, k + 1:k + 4].min(1) >= drop
        hit |= flat & step
    return round(float(hit.mean()), 2)


@pytest.mark.skipif(not FLAG.is_file() or not ROOT.is_dir(), reason="opt-in")
def test_gold_ridge():
    from fullprint.layers import NAMES
    f = NAMES.index("F") + 1
    for d in sorted(ROOT.iterdir()):
        if not (d / "labels.png").is_file() or not (d / "white.png").is_file() or not d.name.startswith("gen00"):
            continue
        L = cv2.cvtColor(np.asarray(Image.open(d / "white.png").convert("RGB")), cv2.COLOR_RGB2LAB)[..., 0]
        L = L.astype(np.float32)
        gold = (d / "labels_person.png").is_file()
        maps = {"built": _l(d / "labels_built.png"), "person": _l(d / "labels_person.png")} if gold \
            else {"now": _l(d / "labels.png")}
        row = {k: {sd: ridge_share(m, L, f, NAMES.index(sd) + 1) for sd in ("L", "R")} for k, m in maps.items()}
        print(d.name, "GOLD" if gold else "", row)
