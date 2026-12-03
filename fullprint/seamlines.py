"""Seam lines from the image model (Codex, 0đ): on the white garment a seam between two white panels has almost no
edge, but the model sees the stitches. It traces every sewn seam in pure red on the white photo; the red is put
back into the white photo's frame (the model redraws the picture: a dense optical flow between its picture and
the white photo, red px masked, measures the ~1-2 px it moved) and saved as `seamlines.png` (255 on a line).

`guide(lines, lab)` turns it into what refine_seam follows: twin stitch rows (a cover stitch, a rib band's
topstitching) closed into one band whose middle is the seam; lines on the garment's outline dropped (the neckline
edge, the shoulder against the wall are no seam between two pieces)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

PROMPT = ("This is a photo of a plain white garment being worn. Trace every SEWN SEAM of the garment with a thin pure "
          "red line (#FF0000, about 3 px wide), drawn exactly on the stitches: where a rib band (neck, cuff, hem) joins "
          "the body (its row(s) of topstitching), each armhole seam where a sleeve joins the body, shoulder seams, side "
          "seams, sleeve and body hem stitching, a hood or pocket seam. Do NOT draw folds, wrinkles, shadows, jewellery "
          "or the garment's outline against the background or skin. Keep the photo itself exactly as it is (same "
          "framing, same size, nothing moved): only add the red lines on top.")
PAD = 40
TWIN_GAP = 9  # px: two parallel stitch rows closer than this are one seam (its middle)


def red_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (r > 170) & (g < 110) & (b < 110) & (r - g > 90)


def align_back(model_rgb: np.ndarray, photo_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """The red of the model's picture moved into the photo's frame: (bool mask, median px the picture moved)."""
    h, w = photo_rgb.shape[:2]
    b = cv2.resize(model_rgb, (w, h), interpolation=cv2.INTER_AREA)
    red = red_mask(b)
    ga = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    cover = cv2.dilate(red.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gb[cover] = ga[cover]  # the lines are not in the photo: do not let them pull the flow
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(ga, gb, None)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    back = cv2.remap(red.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR) > 0.3
    return back, float(np.median(np.hypot(flow[..., 0], flow[..., 1])))


def draw(client, photo: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, dict]:
    """One model call on the garment's box (padded): (uint8 mask in the photo's frame, info)."""
    h, w = lab.shape
    ys, xs = np.nonzero(lab > 0)
    if not len(ys):
        raise ValueError("no garment in the panel map")
    x0, y0 = max(0, int(xs.min()) - PAD), max(0, int(ys.min()) - PAD)
    x1, y1 = min(w, int(xs.max()) + PAD + 1), min(h, int(ys.max()) + PAD + 1)
    crop = photo[y0:y1, x0:x1]
    out = np.asarray(client.edit_image(Image.fromarray(crop), PROMPT).convert("RGB"))
    m, moved = align_back(out, crop)
    full = np.zeros((h, w), np.uint8)
    full[y0:y1, x0:x1] = m.astype(np.uint8) * 255
    return full, {"box": [x0, y0, x1, y1], "moved_px": round(moved, 2), "line_px": int(m.sum()),
                  "model_size": list(out.shape[1::-1])}


def guide(lines: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """float32 map, highest on the middle of each seam line, 0 away from lines and on the garment's outline."""
    m = (lines > 0).astype(np.uint8)
    g = (lab > 0).astype(np.uint8)
    m[cv2.distanceTransform(g, cv2.DIST_L2, 3) <= 4] = 0  # the outline is not a seam between pieces
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TWIN_GAP, TWIN_GAP))
    band = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    dt = cv2.distanceTransform(band, cv2.DIST_L2, 3)
    # normalise per band: the middle of a thin line and of a twin band both peak at ~1
    peak = cv2.dilate(dt, np.ones((TWIN_GAP, TWIN_GAP), np.uint8))
    return cv2.GaussianBlur((dt / np.maximum(peak, 1e-3)).astype(np.float32) * (band > 0), (0, 0), 1.0)


def off_lines(lab: np.ndarray, lines: np.ndarray, tol: float = 3.0, reach: float = 15.0) -> np.ndarray:
    """Piece / piece border px more than `tol` px from the middle of a seam line that runs within `reach` px:
    a seam drawn off its stitches."""
    gd = guide(lines, lab)
    mid = (gd > 0.05) & (gd >= 0.5 * cv2.dilate(gd, np.ones((TWIN_GAP, TWIN_GAP), np.uint8)))
    if not mid.any():
        return np.zeros(lab.shape, bool)
    dist = cv2.distanceTransform((~mid).astype(np.uint8), cv2.DIST_L2, 3)
    g = lab > 0
    e = np.zeros(lab.shape, bool)
    r = (lab[:, 1:] != lab[:, :-1]) & g[:, 1:] & g[:, :-1]
    d = (lab[1:] != lab[:-1]) & g[1:] & g[:-1]
    e[:, 1:] |= r
    e[1:] |= d
    # near the outline the traced line is dropped (guide) and the seam fades into the corner: not judged there
    inner = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3) > 8
    return e & inner & (dist > tol) & (dist <= reach)


def snap_all(lab: np.ndarray, photo: np.ndarray, lines: np.ndarray, band: int = 12) -> np.ndarray:
    """Every border between two pieces moved onto the traced seam running within `band` px (pixels.refine_seam with
    the guide); a border with no traced seam near stays."""
    from fullprint import pixels
    gd = guide(lines, lab)
    out = lab
    h, w = lab.shape
    vals = [int(v) for v in np.unique(lab) if v > 0]
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            A = out == a
            touch = A & (cv2.dilate((out == b).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            if touch.sum() < 8:
                continue
            ys, xs = np.nonzero(touch)
            box = [max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4),
                   min(w, int(xs.max()) + 5), min(h, int(ys.max()) + 5)]
            try:
                nxt = pixels.refine_seam(out, photo, box, pixels.NAMES[a - 1], pixels.NAMES[b - 1], band,
                                         near=0.1, guide=gd)
            except pixels.PixelError:
                continue
            out = pixels.smooth_borders(nxt, box)
    return out
