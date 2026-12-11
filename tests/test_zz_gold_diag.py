"""Opt-in diag: scripts/split_gold.py on the project's gold set (templates with labels_person.png), with this
checkout's code. Read-only. Run: AOP_GOLD_SPLIT=1 .venv/bin/pytest -q -s -k gold_split tests/test_zz_gold_diag.py"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop")


FLAG = Path(__file__).resolve().parents[1] / ".cache" / "aop_gold_split"  # or this file exists


@pytest.mark.skipif(not (os.environ.get("AOP_GOLD_SPLIT") or FLAG.is_file()) or not ROOT.is_dir(), reason="opt-in")
def test_gold_split():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import split_gold
    from fullprint.service import Service
    svc = Service(ROOT)
    for d in sorted((ROOT / "templates").iterdir()):
        if not (d / "labels_person.png").is_file():
            continue
        r = split_gold.judge(svc, d.name, os.environ.get("AOP_GOLD_MAP", "labels_built.png"))
        if r is None:
            continue
        print(f"{r['id']}: diff {r['diff_px']} px, recall {r['recall']}")
        for b in r["blobs"]:
            print(f"   {b['px']:5d} px {b['change']:12s} at {b['box']} flagged by {b['flagged_by'] or '-'}")
        print("   seams:", ", ".join(f"{k} mean {v['mean']} p90 {v['p90']}" for k, v in
                                     sorted(r["seams"].items(), key=lambda kv: -kv[1]["p90"])[:5]))
