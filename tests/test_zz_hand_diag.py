"""Opt-in: the person's own work on gen0027 (2026-12-09: "lưới tay trái tôi làm đẹp, tôi cũng tách vùng đẹp") must pass.
L's hem runs on under the folded arm's hand (service.OCCLUDED_SLEEVES: was 55, "17 px off" the hand's edge) and the
split along the fingers is no fault (pixels.hand_rim: L was 77). Read-only on jobs/aop.
Run: AOP_HAND_DIAG=1 .venv/bin/pytest -q -s tests/test_zz_hand_diag.py"""
import os
from pathlib import Path

import pytest

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop")
TID = "gen0027fd5c84"


@pytest.mark.skipif(not os.environ.get("AOP_HAND_DIAG") or not (ROOT / "templates" / TID).is_dir(),
                    reason="opt-in diag on the real sample")
def test_person_grid_and_split_pass():
    from fullprint import checks
    from fullprint.service import Service
    s = Service(ROOT)
    v = s.grid_check(TID, "L")["verdict"]
    print("grid L", v["score"], v["ok"])
    assert v["ok"]
    _, _, _, _, lab = s._pix(TID)
    sp = checks.score_split(s.split_check(TID), int((lab > 0).sum()))
    print("split", sp["score"], {k: x["score"] for k, x in sp["pieces"].items()})
    assert sp["pieces"]["L"]["ok"]
