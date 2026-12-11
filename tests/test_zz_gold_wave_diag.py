"""Opt-in diag: coarse waves (pixels.wavy_seams with a wide sigma) on the gold set's built vs person maps, and on
the other templates' current maps (false flags). Runs when .cache/aop_gold_split exists:
.venv/bin/pytest -q -s -k gold_wave tests/test_zz_gold_wave_diag.py"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
FLAG = Path(__file__).resolve().parents[1] / ".cache" / "aop_gold_split"


def _l(p):
    a = np.asarray(Image.open(p))
    return a[..., 0] if a.ndim == 3 else a


@pytest.mark.skipif(not FLAG.is_file() or not ROOT.is_dir(), reason="opt-in")
def test_gold_wave():
    from fullprint import pixels
    for sig in (30.0, 45.0, 60.0):
        print("sigma", sig)
        for d in sorted(ROOT.iterdir()):
            if not (d / "labels.png").is_file() or not d.name.startswith("gen00"):
                continue
            gold = (d / "labels_person.png").is_file()
            maps = {"built": _l(d / "labels_built.png"), "person": _l(d / "labels_person.png")} if gold \
                else {"now": _l(d / "labels.png")}
            row = {}
            for k, lab in maps.items():
                w = pixels.wavy_seams(lab, sig)
                row[k] = int(w.sum())
                if gold and k == "built":
                    P = maps["person"]
                    blob = P != lab
                    row["on_blob"] = int((w & np.asarray(
                        __import__("cv2").dilate(blob.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).sum())
            print("  ", d.name, "GOLD" if gold else "", row)
