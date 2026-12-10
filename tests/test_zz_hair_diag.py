"""Opt-in diag: the body's photo landmarks of templates (ids in AOP_DIAG_ID or the file .cache/aop_diag_id,
pytest -s -k hair_diag)."""
import os
from pathlib import Path

import pytest

ROOT = Path("/Users/buithanhtung/mockup-generate-fullprint/jobs/aop")
_F = Path(__file__).resolve().parents[1] / ".cache" / "aop_diag_id"
if not os.environ.get("AOP_DIAG_ID") and _F.exists():
    os.environ["AOP_DIAG_ID"] = _F.read_text().strip()


@pytest.mark.skipif(not os.environ.get("AOP_DIAG_ID"), reason="opt-in diag")
def test_hair_diag(monkeypatch):
    from fullprint import printfile
    from fullprint import render as draw
    from fullprint.service import Service
    orig = printfile._body_landmarks_photo
    seen = []

    def spy(xy, *a, **k):
        out = orig(xy, *a, **k)
        if out:
            seen.append({kk: tuple(int(v) for v in xy[vv]) for kk, vv in out.items() if not kk.startswith("_")})
            seen[-1]["_scale"] = out.get("_scale")
            seen[-1]["_wscale"] = out.get("_wscale")
        return out
    monkeypatch.setattr(printfile, "_body_landmarks_photo", spy)
    monkeypatch.setattr(draw, "_memo", lambda kind, key, fn: fn())
    svc = Service(ROOT, read_roots=[])
    for tid in os.environ["AOP_DIAG_ID"].split(","):
        seen.clear()
        for piece in ("F", "B"):
            try:
                svc.print_grid(tid, piece)
            except Exception as e:  # noqa: BLE001
                print(tid, piece, "err", e)
        print(tid, seen)


@pytest.mark.skipif(not os.environ.get("AOP_DIAG_ID"), reason="opt-in diag")
def test_row_even_diag():
    """row_even of every template's body (F / B), its saved or machine grid: where the threshold sits."""
    from fullprint.service import Service
    svc = Service(ROOT, read_roots=[])
    for tid in os.environ["AOP_DIAG_ID"].split(","):
        for piece in ("F", "B"):
            try:
                g = svc.grid_check(tid, piece)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(g, tuple):
                g = g[1] if isinstance(g[1], dict) else g[0]
            print(tid, piece, g.get("row_even"), g.get("verdict", {}).get("score"), g.get("saved"))


@pytest.mark.skipif(not os.environ.get("AOP_DIAG_ID"), reason="opt-in diag")
def test_white_diag():
    """Step 1's check before a panel map (changed_garment) against after (labels): where the colour comes from."""
    import cv2
    import numpy as np

    from fullprint import checks
    from fullprint.service import Service
    svc = Service(ROOT, read_roots=[])
    for tid in os.environ["AOP_DIAG_ID"].split(","):
        try:
            o, w, g = svc._white_pair(tid)
        except Exception as e:  # noqa: BLE001
            print(tid, "err", e)
            continue
        pre = checks.changed_garment(o, w)
        a = checks.white_check(o, w, None)
        b = checks.white_check(o, w, g)
        lab = cv2.cvtColor(w, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        col = (chroma > 14)
        same = np.abs(o.astype(np.int16) - w.astype(np.int16)).max(2) <= 30
        info = {}
        if pre is not None and g is not None:
            pe = cv2.erode(pre.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            extra = pe & ~g.astype(bool)
            info = {"pre_px": int(pe.sum()), "extra_px": int(extra.sum()), "col_extra": int((col & extra).sum()),
                    "col_extra_same": int((col & extra & same).sum()), "col_in": int((col & pe & g.astype(bool)).sum()),
                    "col_in_same": int((col & pe & g.astype(bool) & same).sum())}
        print(tid, "pre", a["colour_left"], "post", b["colour_left"], info)
