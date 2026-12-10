"""Opt-in diag: step 1's alignment numbers (every fallback) for the template ids in .cache/aop_diag_id.
Run: .venv/bin/pytest -q -s -k align_diag tests/test_zz_align_diag.py"""
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")
IDS = Path(__file__).resolve().parents[1] / ".cache" / "aop_diag_id"


@pytest.mark.skipif(not IDS.is_file(), reason="no diag ids")
def test_align_diag():
    from fullprint.steps import normalize as nz
    for tid in IDS.read_text().split():
        d = ROOT / tid
        if not (d / "original.png").is_file() or not (d / "white.png").is_file():
            continue
        a = Image.open(d / "original.png").convert("RGB")
        b = Image.open(d / "white.png").convert("RGB").resize(a.size)
        row = {"align": nz.align(a, b)[2]}
        for fb in nz.FALLBACKS:
            ok, _, info = fb(a, b)
            row[fb.__name__] = (ok, info)
        print(tid, row)
