"""Trial: SAM 2 places the panel borders the AI paint map only roughly knows (0 AI cost, local CPU).

    .venv/bin/python scripts/aop_sam.py IN_DIR [--variant name]

IN_DIR/<id>/{auto.png, gold.png, original.png}: auto = the pipeline's labels, gold = the hand-checked map.
For each panel of the auto map SAM 2 gets the panel's box, positive points inside it (eroded) and negative points
in the neighbouring panels / background; its logits then decide the label of every pixel within `band` px of an
auto border (only between the labels found nearby). Elsewhere the auto map is kept. Prints the loop metric
(scripts/aop_loop.compare) for auto and SAM, and saves IN_DIR/<id>/sam-<variant>.png."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aop_loop import borders, compare  # noqa: E402
from fullprint import vision  # noqa: E402

VARIANTS = {
    "b12": {"band": 12, "pos": 12, "neg": 12, "margin": 0.0},
    "b8": {"band": 8, "pos": 12, "neg": 12, "margin": 0.0},
    "b20": {"band": 20, "pos": 12, "neg": 12, "margin": 0.0},
    "b12_m2": {"band": 12, "pos": 12, "neg": 12, "margin": 2.0},
    "b12_p24": {"band": 12, "pos": 24, "neg": 24, "margin": 0.0},
    "out6": {"outline": True, "band": 6, "pos": 24, "neg": 24},
    "out12": {"outline": True, "band": 12, "pos": 24, "neg": 24},
    "out6_t1": {"outline": True, "band": 6, "pos": 24, "neg": 24, "thr": 1.0},
    "out6_tm1": {"outline": True, "band": 6, "pos": 24, "neg": 24, "thr": -1.0},
    "tile384_b6": {"outline": True, "tiles": 384, "band": 6, "pos": 12, "neg": 12},
    "tile256_b6": {"outline": True, "tiles": 256, "band": 6, "pos": 12, "neg": 12},
    "tile384_b4": {"outline": True, "tiles": 384, "band": 4, "pos": 12, "neg": 12},
    "tile384_b10": {"outline": True, "tiles": 384, "band": 10, "pos": 12, "neg": 12},
}


def tiled_logits(v: vision.Vision, photo: Image.Image, g: np.ndarray, size: int, rng, o: dict) -> np.ndarray:
    """SAM 2 on crops of `size` px along the outline (its mask is 256 px a side: on the whole 1536 px photo one mask
    px is 6 photo px and the outline shrinks; on a 384 px crop it is 1.5 px). Logits averaged with a Hann weight."""
    h, w = g.shape
    gb = borders(g.astype(np.int32))
    acc = np.zeros((h, w), np.float32)
    wt = np.zeros((h, w), np.float32)
    step = size // 2
    hann = np.outer(np.hanning(size + 2)[1:-1], np.hanning(size + 2)[1:-1]).astype(np.float32) + 1e-3
    inner = cv2.erode(g, np.ones((15, 15), np.uint8)) > 0
    outer = cv2.dilate(g, np.ones((15, 15), np.uint8)) == 0
    for y0 in range(0, max(1, h - size + step), step):
        for x0 in range(0, max(1, w - size + step), step):
            y0c, x0c = min(y0, h - size), min(x0, w - size)
            if not gb[y0c:y0c + size, x0c:x0c + size].any():
                continue
            sl = (slice(y0c, y0c + size), slice(x0c, x0c + size))
            pos = sample(inner[sl], o["pos"], rng)
            neg = sample(outer[sl], o["neg"], rng)
            if not pos or not neg:
                continue
            crop = photo.crop((x0c, y0c, x0c + size, y0c + size))
            ys, xs = np.nonzero(g[sl])
            box = [xs.min(), ys.min(), xs.max(), ys.max()]
            lg = v.segment(crop, box, pos + neg, [1] * len(pos) + [0] * len(neg))
            acc[sl] += np.clip(lg, -20, 20) * hann
            wt[sl] += hann
    return np.where(wt > 0, acc / np.maximum(wt, 1e-6), np.where(g > 0, 20.0, -20.0)).astype(np.float32)


def sam_outline(v: vision.Vision, photo: Image.Image, lab: np.ndarray, o: dict) -> tuple[np.ndarray, dict]:
    """SAM 2 for the garment's outline only (garment vs wall / skin); the panel seams stay the auto map's
    (same-colour cloth: SAM cannot see a seam). New garment px take the nearest auto panel."""
    rng = np.random.default_rng(0)
    h, w = lab.shape
    g = (lab > 0).astype(np.uint8)
    inner = cv2.erode(g, np.ones((21, 21), np.uint8)) > 0
    ring = (cv2.dilate(g, np.ones((41, 41), np.uint8)) > 0) & (cv2.dilate(g, np.ones((11, 11), np.uint8)) == 0)
    pos, neg = sample(inner, o["pos"], rng), sample(ring, o["neg"], rng)
    ys, xs = np.nonzero(g)
    box = [max(0, xs.min() - 8), max(0, ys.min() - 8), min(w - 1, xs.max() + 8), min(h - 1, ys.max() + 8)]
    if o.get("tiles"):
        lg = tiled_logits(v, photo, g, o["tiles"], rng, o)
    else:
        lg = v.segment(photo, box, pos + neg, [1] * len(pos) + [0] * len(neg))
    k = np.ones((2 * o["band"] + 1,) * 2, np.uint8)
    edge = cv2.dilate(g, k) - cv2.erode(g, k) > 0
    sam = lg > o.get("thr", 0.0)
    newg = np.where(edge, sam, g > 0)
    out = np.where(newg, lab, 0)
    add = newg & (lab == 0)
    if add.any():
        _, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(int(idx.max()) + 1, np.int32)
        zy, zx = np.nonzero(lab > 0)
        src[idx[zy, zx]] = lab[zy, zx]
        out[add] = src[idx[add]]
    # keep only the garment's big parts (SAM blobs off the edge band are not allowed anyway)
    return out.astype(np.int32), {"changed": int((out != lab).sum())}


def sample(mask: np.ndarray, n: int, rng) -> list:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return []
    idx = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    return [[int(xs[i]), int(ys[i])] for i in idx]


def sam_labels(v: vision.Vision, photo: Image.Image, lab: np.ndarray, o: dict) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(0)
    h, w = lab.shape
    vals = [int(x) for x in np.unique(lab)]
    k5 = np.ones((15, 15), np.uint8)
    logit = {}
    for val in vals:
        m = (lab == val).astype(np.uint8)
        if m.sum() < 200:
            continue
        inner = cv2.erode(m, k5) > 0
        if not inner.any():
            inner = m > 0
        ring = (cv2.dilate(m, np.ones((61, 61), np.uint8)) > 0) & (cv2.dilate(m, k5) == 0)
        pos, neg = sample(inner, o["pos"], rng), sample(ring, o["neg"], rng)
        if val == 0:  # the background: the box is the whole image
            box = [0, 0, w - 1, h - 1]
        else:
            ys, xs = np.nonzero(m)
            pad = 8
            box = [max(0, xs.min() - pad), max(0, ys.min() - pad), min(w - 1, xs.max() + pad), min(h - 1, ys.max() + pad)]
        logit[val] = v.segment(photo, box, pos + neg, [1] * len(pos) + [0] * len(neg))
    out = lab.copy()
    band = cv2.dilate(borders(lab).astype(np.uint8), np.ones((2 * o["band"] + 1,) * 2, np.uint8)) > 0
    # candidates per pixel: labels present within band px
    best = np.full((h, w), -1e9, np.float32)
    arg = lab.copy()
    for val, lg in logit.items():
        near = cv2.dilate((lab == val).astype(np.uint8), np.ones((2 * o["band"] + 1,) * 2, np.uint8)) > 0
        s = np.where(near, lg, -1e9).astype(np.float32)
        if o["margin"]:
            s = s + np.where(lab == val, o["margin"], 0).astype(np.float32)  # the auto label wins ties
        better = s > best
        best[better] = s[better]
        arg[better] = val
    out[band] = arg[band]
    # tidy: drop components under 40 px (back to the auto label)
    for val in np.unique(out):
        mv = (out == val).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(mv, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 40:
                out[cc == i] = lab[cc == i]
    return out, {"pieces": len(logit)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--variants", default="b12")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    v = vision.get()
    assert v is not None, "vision models not installed"
    rows = []
    for d in sorted(p for p in Path(a.inp).iterdir() if (p / "gold.png").is_file()):
        if a.ids and d.name not in a.ids.split(","):
            continue
        gold = np.asarray(Image.open(d / "gold.png"), np.int32)
        auto = np.asarray(Image.open(d / "auto.png"), np.int32)
        photo = Image.open(d / "original.png").convert("RGB").resize(gold.shape[::-1], Image.LANCZOS)
        base = compare(auto, gold)[0]
        print(d.name, "auto", json.dumps({k: base[k] for k in ("errors", "border_errors", "jagged", "specks")}), flush=True)
        rows.append({"id": d.name, "variant": "auto", **base})
        for name in a.variants.split(","):
            t0 = time.time()
            fn = sam_outline if VARIANTS[name].get("outline") else sam_labels
            out, info = fn(v, photo, auto, VARIANTS[name])
            m = compare(out, gold)[0]
            Image.fromarray(out.astype(np.uint8)).save(d / f"sam-{name}.png")
            print(d.name, name, json.dumps({k: m[k] for k in ("errors", "border_errors", "jagged", "specks")}),
                  f"{time.time() - t0:.0f}s", flush=True)
            rows.append({"id": d.name, "variant": name, **m})
    (Path(a.inp) / f"results-{time.strftime('%H%M%S')}.json").write_text(json.dumps(rows, indent=1))
    for name in ["auto"] + a.variants.split(","):
        print(name, "TOTAL", sum(r["errors"] for r in rows if r["variant"] == name))


if __name__ == "__main__":
    main()
