"""Opt-in diag: the traced stitches lying deep inside a body / sleeve piece (pixels.seam_inside) per template in
.cache/aop_diag_id: each stretch's piece, px, distance-to-outline span, box.
Run: .venv/bin/pytest -q -s -k inner_diag tests/test_zz_inner_diag.py"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
IDS = Path(__file__).resolve().parents[1] / ".cache" / "aop_diag_id"


@pytest.mark.skipif(not IDS.is_file(), reason="no diag ids")
def test_inner_diag():
    from fullprint import pixels
    from fullprint.layers import NAMES
    for tid in IDS.read_text().split():
        d = ROOT / tid
        if not (d / "seamlines.png").is_file() or not (d / "labels.png").is_file():
            continue
        lab = np.asarray(Image.open(d / "labels.png"))
        lines = np.asarray(Image.open(d / "seamlines.png").convert("L"))
        lines = lines[:lab.shape[0], :lab.shape[1]] > 0
        edge = np.zeros(lab.shape, bool)
        edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        edge[:, 1:] |= lab[:, :-1] != lab[:, 1:]
        edge[:-1] |= lab[:-1] != lab[1:]
        edge[1:] |= lab[:-1] != lab[1:]
        db = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
        do = cv2.distanceTransform(np.pad((lab > 0).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        ids = [NAMES.index(k) + 1 for k in pixels.INNER_PIECES]
        cand = lines & np.isin(lab, ids) & (db >= pixels.INNER_DEEP)
        n, cc = cv2.connectedComponents(cv2.dilate(cand.astype(np.uint8), np.ones((5, 5), np.uint8)))
        rows = []
        for i in range(1, n):
            comp = (cc == i) & cand
            if comp.sum() < 20:
                continue
            ys, xs = np.nonzero(comp)
            dv = do[comp]
            piece = NAMES[int(np.bincount(lab[comp]).argmax()) - 1]
            rows.append((piece, int(comp.sum()), round(float(dv.min())), round(float(dv.max())),
                         [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        flagged = int(pixels.seam_inside(lab, lines.astype(np.uint8)).sum())
        print(tid, "flagged", flagged, sorted(rows, key=lambda r: -r[1])[:8])
