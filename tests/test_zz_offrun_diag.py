"""Opt-in diag (runs only when selected with -k join_diag): what auto.join_parts adds to each body / sleeve piece of
every built template under jobs/aop (read-only), to check a change of the join on all of them."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop/templates")


def test_join_diag(request):
    if "join_diag" not in (request.config.getoption("keyword") or ""):
        pytest.skip("opt-in: -k join_diag")
    from fullprint.auto import JOIN_SKIP, join_parts
    from fullprint.layers import NAMES
    skip = [NAMES.index(s) + 1 for s in JOIN_SKIP if s in NAMES]
    for d in sorted(ROOT.iterdir()) if ROOT.is_dir() else []:
        if not (d / "labels.png").is_file():
            continue
        lab = np.asarray(Image.open(d / "labels.png").convert("L"), np.int32)
        for p in ("F", "B", "L", "R"):
            m = (lab == NAMES.index(p) + 1).astype(np.uint8)
            if m.sum() < 500:
                continue
            add = int(join_parts(m, lab, skip).sum() - m.sum())
            if add:
                print(d.name, p, "added", add)
