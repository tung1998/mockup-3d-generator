"""Step 2 against the person's own corrections: every template with a labels_person.png (the map as the person saved
it from the piece editor) is a gold sample. For each, the map the machine / agent built (labels_built.png, or
--map <file> under the template folder) is compared with it:
  - recall: of the corrected blobs (>= MIN_BLOB px where built != person), how many some split measure flags (within
    a few px) - a blob no measure sees is a fault the loop cannot find by itself;
  - seam offset: per border pair (F|L, F|R, F|none, ...) the mean / p90 distance (px) of the person's border to the
    built one.
Read-only; runs with this checkout's code.

  .venv/bin/python scripts/split_gold.py [--root jobs/aop] [--map labels.png] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullprint import pixels  # noqa: E402
from fullprint.layers import NAMES  # noqa: E402
from fullprint.service import Service  # noqa: E402

MIN_BLOB = 100  # px: smaller corrections are trims, not a border placed wrong
NEAR = 4  # px a flag may sit off a blob and still count as seeing it


def _read(p: Path) -> np.ndarray:
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return a[..., 0] if a.ndim == 3 else a


def _name(i: int) -> str:
    return "none" if i == 0 else NAMES[i - 1]


def _borders(lab: np.ndarray) -> dict:
    """{(a, b) sorted names: bool map of the px on a's side touching b}."""
    out = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = lab[: lab.shape[0] - dy, : lab.shape[1] - dx]
        b = lab[dy:, dx:]
        m = a != b
        for u, v in set(zip(a[m].tolist(), b[m].tolist())):
            key = tuple(sorted((_name(u), _name(v))))
            if key == ("none", "none"):
                continue
            e = out.setdefault(key, np.zeros(lab.shape, bool))
            sel = m & (a == u) & (b == v)
            e[: lab.shape[0] - dy, : lab.shape[1] - dx] |= sel
    return out


def judge(svc: Service, tid: str, map_name: str) -> dict | None:
    d = svc._dir(tid)
    pf, bf = d / pixels.PERSON_LAB, d / map_name
    if not pf.is_file() or not bf.is_file():
        return None
    _, t, _, photo, lab = svc._pix(tid)
    P = _read(pf).astype(lab.dtype)
    B = _read(bf).astype(lab.dtype)
    if P.shape != B.shape:
        return None
    maps = pixels.defect_maps(photo, B, (B > 0).astype(np.float32), svc._skin_refs(t, d, photo),
                              svc._lines(d, B.shape))
    k = np.ones((2 * NEAR + 1, 2 * NEAR + 1), np.uint8)
    flags = {n: cv2.dilate(m.astype(np.uint8), k) > 0 for n, m in maps.items()
             if isinstance(m, np.ndarray) and m.shape == B.shape and m.dtype == bool}
    n, cc, st, _ = cv2.connectedComponentsWithStats((P != B).astype(np.uint8), 8)
    blobs = []
    for i in range(1, n):
        if st[i, 4] < MIN_BLOB:
            continue
        sel = cc == i
        pairs = {}
        for a, b in zip(B[sel].tolist(), P[sel].tolist()):
            pairs[f"{_name(a)}->{_name(b)}"] = pairs.get(f"{_name(a)}->{_name(b)}", 0) + 1
        by = sorted(k_ for k_, f in flags.items() if f[sel].any())
        blobs.append({"px": int(st[i, 4]), "box": st[i, :4].tolist(), "change": max(pairs, key=pairs.get),
                      "flagged_by": by})
    seams = {}
    eb, ep = _borders(B), _borders(P)
    for key, pe in ep.items():
        be = eb.get(key)
        if be is None or not pe.any():
            continue
        dist = cv2.distanceTransform((~be).astype(np.uint8), cv2.DIST_L2, 3)[pe]
        seams["|".join(key)] = {"mean": round(float(dist.mean()), 1), "p90": round(float(np.percentile(dist, 90)), 1),
                                "px": int(pe.sum())}
    seen = sum(1 for b in blobs if b["flagged_by"])
    return {"id": tid, "map": map_name, "diff_px": int((P != B).sum()), "blobs": blobs,
            "recall": f"{seen}/{len(blobs)}", "seams": seams}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="jobs/aop")
    ap.add_argument("--map", default="labels_built.png", help="the built map to judge, in each template folder")
    ap.add_argument("--json")
    a = ap.parse_args()
    svc = Service(Path(a.root))
    out = []
    for d in sorted((Path(a.root) / "templates").iterdir()):
        if not (d / pixels.PERSON_LAB).is_file():
            continue
        r = judge(svc, d.name, a.map)
        if r is None:
            continue
        out.append(r)
        print(f"{r['id']}: diff {r['diff_px']} px, recall {r['recall']}")
        for b in r["blobs"]:
            print(f"   {b['px']:5d} px {b['change']:12s} at {b['box']} flagged by {b['flagged_by'] or '-'}")
        worst = sorted(r["seams"].items(), key=lambda kv: -kv[1]["p90"])[:4]
        print("   seams (person -> built px):", ", ".join(f"{k} mean {v['mean']} p90 {v['p90']}" for k, v in worst))
    tot = sum(len(r["blobs"]) for r in out)
    seen = sum(1 for r in out for b in r["blobs"] if b["flagged_by"])
    print(f"TOTAL recall {seen}/{tot} on {len(out)} gold templates")
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
