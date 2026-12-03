"""The checks of the three build steps, each run on its own (fullprint.service `step_*`, MCP `step_*` / `grid_*`):

1. white  - the AI's white garment (white.png) against the photo: lined up, no print left.
2. split  - the panel map (labels.png): the pixel harness's issues (fullprint.pixels.issues) summed up.
3. grid   - one piece's fit grid (Layer.printGrid, step 3): the template lattice laid on the photo. Does it cover the
            piece, fold, stretch; does the template's seam outline land on the piece's edge (per side: where to fix).
            `grid_ops` edits a grid (move a block of nodes, an affine, snap the seam onto the edge); `grid_view` draws
            it for an agent or a person to look at.

No AI, no paid call: numpy / OpenCV only."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from fullprint import printfile

SECTORS = ("right", "bottom-right", "bottom", "bottom-left", "left", "top-left", "top", "top-right")  # image axes


# --- step 1: the white garment -------------------------------------------------------------------------------------------
def white_check(original: np.ndarray, white: np.ndarray, garment: np.ndarray | None = None,
                labels: np.ndarray | None = None) -> dict:
    """original, white: (H, W, 3) uint8 at one size; garment: (H, W) bool where the garment is (the split's mask
    if there is one, else the white photo's silhouette). Numbers + a verdict list (empty = good)."""
    from fullprint.steps.normalize import _silhouette, align

    a, b = Image.fromarray(original), Image.fromarray(white)
    ok, _, info = align(a, b)
    g = garment if garment is not None else _silhouette(b).astype(bool)
    g = cv2.erode(g.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)  # off the outline's blend
    lab = cv2.cvtColor(white, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    L = lab[..., 0]
    smooth = cv2.GaussianBlur(L, (0, 0), 9)
    n = max(1, int(g.sum()))
    colour = float(((chroma > 14) & g).sum() / n)  # a white garment has no colour: print / dye left
    # sharp dark marks (print lines left). Deep creases are sharp too but gather by the outline (armpits, sides)
    # and the seams, and a necklace is no print: marks are counted inside, 25 px off the outline and 12 px off
    # the piece seams (`labels`, the split's panel map)
    gm = cv2.erode(g.astype(np.uint8), np.ones((37, 37), np.uint8)).astype(bool)
    if labels is not None and labels.shape == g.shape:
        r_, d_ = labels[:, :-1] != labels[:, 1:], labels[:-1] != labels[1:]
        sm = np.zeros(g.shape, bool)
        sm[:, :-1] |= r_
        sm[:-1] |= d_
        gm &= ~(cv2.dilate(sm.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
    marks = float((((smooth - L) > 22) & gm).sum() / max(1, int(gm.sum())))
    out = {"aligned": bool(ok), "align": info, "garment_px": n, "colour_left": round(colour, 4),
           "marks_left": round(marks, 4), "brightness_p50": round(float(np.median(L[g])) if g.any() else 0, 1)}
    issues = []
    if not ok:
        issues.append("ảnh áo trắng không khớp vị trí với ảnh gốc: chạy lại bước này")
    if colour > 0.02:
        issues.append(f"{colour:.1%} áo vẫn còn màu (sót hình in / màu nhuộm)")
    if marks > 0.01:
        issues.append(f"{marks:.1%} áo còn vệt tối sắc (sót nét in)")
    if g.any() and np.median(L[g]) < 150:
        issues.append("áo chưa trắng (độ sáng trung vị < 150)")
    out["issues"] = issues
    out["ok"] = not issues
    return out


def white_view(original: np.ndarray, white: np.ndarray, garment: np.ndarray | None = None, size: int = 1400) -> bytes:
    """Original | white | the colour / marks left (red) on the white, side by side."""
    lab = cv2.cvtColor(white, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    bad = (chroma > 14) | ((cv2.GaussianBlur(lab[..., 0], (0, 0), 9) - lab[..., 0]) > 22)
    if garment is not None:
        bad &= garment
    flag = white.copy()
    flag[bad] = (255, 0, 0)
    strip = np.concatenate([original, white, flag], 1)
    im = Image.fromarray(strip)
    im.thumbnail((size * 3, size))
    return _png(im)


# --- step 2: the panel map -----------------------------------------------------------------------------------------------
def split_summary(found: list[dict], labels: np.ndarray) -> dict:
    """The pixel harness's issues summed up, with the panels found and their size."""
    from fullprint.layers import NAMES

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    panels = {NAMES[i - 1] if 0 < i <= len(NAMES) else str(i): int(c) for i, c in zip(ids, counts)}
    kinds: dict[str, int] = {}
    for f in found:
        for k, v in (f.get("kinds") or {}).items():
            kinds[k] = kinds.get(k, 0) + int(v)
    px = sum(kinds.values())
    return {"panels": panels, "issues": len(found), "flagged_px": px, "by_kind": kinds, "ok": px < 400,
            "top": [{k: f[k] for k in ("box", "score", "kinds") if k in f} for f in found[:5]],
            "note": "flagged px are what the checks count (fringe, uncovered, bleed, jagged, ragged, off_edge, skin_in); "
                    "they also flag look-alike edges (a beige wall by white cloth in shade): look before fixing"}


# --- step 3: one piece's fit grid ----------------------------------------------------------------------------------------
def _border(cols: int, rows: int) -> list[int]:
    """The lattice's outer nodes in order round it (top, right, bottom, left)."""
    c1 = cols + 1
    top = list(range(cols + 1))
    right = [j * c1 + cols for j in range(1, rows + 1)]
    bottom = [rows * c1 + i for i in range(cols - 1, -1, -1)]
    left = [j * c1 for j in range(rows - 1, 0, -1)]
    return top + right + bottom + left


def st_to_photo(points: np.ndarray, cols: int, rows: int, st: np.ndarray) -> np.ndarray:
    """Template fractions of the piece's box -> photo px through the grid (the same two triangles per cell as
    printfile.grid_tris; outside [0, 1] the edge cell carried on)."""
    P = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    st = np.asarray(st, np.float64).reshape(-1, 2)
    x, y = st[:, 0] * cols, st[:, 1] * rows
    i = np.clip(np.floor(x).astype(int), 0, cols - 1)
    j = np.clip(np.floor(y).astype(int), 0, rows - 1)
    u, v = x - i, y - j
    p00, p10, p01, p11 = P[j, i], P[j, i + 1], P[j + 1, i], P[j + 1, i + 1]
    up = (u >= v)[:, None]  # triangle (00, 10, 11) else (00, 11, 01)
    a = np.where(up, p00 + (p10 - p00) * u[:, None] + (p11 - p10) * v[:, None],
                 p00 + (p11 - p01) * u[:, None] + (p01 - p00) * v[:, None])
    return a


def _polyline(pts: np.ndarray, step: float = 2.0, closed: bool = True) -> np.ndarray:
    pts = np.asarray(pts, np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(a + (b - a) * t)
    out.append(pts[-1:])
    return np.vstack(out)


def seam_st(part: dict | None, crop) -> np.ndarray | None:
    """The template's seam outline of a piece as fractions of its print box (None: a band / no outline)."""
    poly = (part or {}).get("polygon")
    if not poly:
        return None
    x, y, w, h = crop
    return (np.asarray(poly, np.float64) - (x, y)) / (w, h)


def _span_label(vis) -> str:
    from fullprint.printfile import span
    lo, hi = span(vis)
    return "" if (lo, hi) == (0.0, 1.0) else f" (shows {lo:.0%}-{hi:.0%} across)"


def target_st(seam: np.ndarray | None, vis=1.0, n: int = 256) -> np.ndarray:
    """What should land on the piece's edge, in box fractions: the seam outline, or (a band, a box-only piece) the
    box itself. `vis` < 1 (a sleeve, a cuff: only its front shows): the middle `vis` of each row, as the fit
    (printfile._fit_profiles) lays it - its two side lines are where the piece turns out of sight."""
    from fullprint.printfile import span
    lo, hi = span(vis)
    if seam is None:
        return np.array([[lo, 0], [hi, 0], [hi, 1], [lo, 1]], np.float64)
    # the outline cut to the piece's box (a sweat's front outline takes in its hem rib, the hem piece's own box)
    img = np.zeros((n, n), np.uint8)
    cv2.fillPoly(img, [np.rint(seam * (n - 1) * 4).astype(np.int32)], 1, shift=2)
    if (lo, hi) == (0.0, 1.0):
        cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return seam
        return max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64) / (n - 1)
    left, right = [], []
    for r in range(n):
        xs = np.flatnonzero(img[r])
        if len(xs) < 2:
            continue
        left.append((xs[0] + (xs[-1] - xs[0]) * lo, r))
        right.append((xs[0] + (xs[-1] - xs[0]) * hi, r))
    # a horizontal bottom edge's last raster row can be a stub of it (as printfile.sleeve_outline_parts drops it)
    wd = [b[0] - a[0] for a, b in zip(left, right)]
    while len(left) > 8 and wd[-1] < 0.9 * wd[-4]:
        left, right, wd = left[:-1], right[:-1], wd[:-1]
    if len(left) < 2:
        return seam
    return np.asarray(left + right[::-1], np.float64) / (n - 1)


def grid_check(points, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None = None,
               vis=1.0, covered: np.ndarray | None = None) -> dict:
    """One piece's grid: points (n, 2) photo px of the lattice nodes, mask (H, W) bool the piece in the photo,
    seam the template's outline (seam_st; None for a band: its box). Numbers, per-side seam offsets, verdict."""
    h, w = mask.shape
    P = np.asarray(points, np.float64)
    tris = printfile.grid_tris(cols, rows)
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    sign = np.sign(np.median(area)) or 1.0
    # folds only count on the piece (a band's / sleeve's lattice runs on past where it turns out of sight)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    tc = np.clip(np.round((a + b + c) / 3).astype(int), 0, (w - 1, h - 1))
    folded = ((area * sign) <= 1e-6) & near[tc[:, 1], tc[:, 0]]
    folds = int(folded.sum())
    fold_cells = sorted({(int(k // 2 % cols), int(k // 2 // cols)) for k in np.flatnonzero(folded)})  # (c, r) cells
    hull = _tri_index(P, tris, 0, 0, w, h) > 0  # the union of the cells (a folded border would cut a polygon fill)
    n = max(1, int(mask.sum()))
    uncovered = mask & ~hull
    cell = np.abs(area[0::2] + area[1::2]) / 2
    cen = (P[tris[0::2, 0]] + P[tris[0::2, 2]]) / 2
    ci = np.clip(np.round(cen).astype(int), 0, (w - 1, h - 1))
    inside = mask[ci[:, 1], ci[:, 0]]
    on = cell[inside] if inside.any() else cell
    stretch = float(on.max() / max(1e-6, np.median(on))) if len(on) else 0.0
    squash = float(np.median(on) / max(1e-6, on.min())) if len(on) else 0.0
    # the seam (or a band's box) laid on the photo vs the piece's edge: for each point along it, the nearest edge px
    # (the edge also runs where something covers the piece - an arm, a hand -, so the seam is measured to the edge,
    # not the edge to the seam)
    line = st_to_photo(P, cols, rows, _polyline(target_st(seam, vis), step=0.002))
    edge = (mask ^ cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    edge[[0, -1], :] = False
    edge[:, [0, -1]] = False
    li = np.round(line).astype(int)
    # inside the picture, off its frame (a piece the frame cuts has no seam there to find)
    keep = (li[:, 0] >= 4) & (li[:, 0] < w - 4) & (li[:, 1] >= 4) & (li[:, 1] < h - 4)
    # where the piece runs into the frame (a tee's hem below the picture), the seam laid just inside it has no edge
    # to meet either - its nearest edge is a side, far off: a band along that frame side is out of reach too
    fm = max(12, int(0.03 * min(h, w)))
    for touch, near_side in ((mask[-1].sum() > 20, li[:, 1] >= h - fm), (mask[0].sum() > 20, li[:, 1] < fm),
                             (mask[:, -1].sum() > 20, li[:, 0] >= w - fm), (mask[:, 0].sum() > 20, li[:, 0] < fm)):
        if touch:
            keep &= ~near_side
    if covered is not None and covered.any():  # the seam under a piece on top (a pocket): out of sight
        cov = cv2.dilate(covered.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)  # to the hem below
        keep[keep] = ~cov[li[keep, 1], li[keep, 0]]
    sides, d_line, d_edge = {}, np.zeros(0), np.zeros(0)
    if edge.any() and keep.any():
        dist, lab = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(edge)  # label k (1-based) = the k-th zero px in row-major order
        order = np.zeros(lab.max() + 1, np.int64)
        order[lab[zy, zx]] = np.arange(len(zx))
        pts = li[keep]
        d_line = dist[pts[:, 1], pts[:, 0]]
        near = order[lab[pts[:, 1], pts[:, 0]]]
        vec = np.c_[zx[near], zy[near]] - pts  # seam point -> nearest edge px
        ln = np.ones((h, w), np.uint8)
        ln[pts[:, 1], pts[:, 0]] = 0
        ey, ex = np.nonzero(edge)
        d_edge = cv2.distanceTransform(ln, cv2.DIST_L2, 3)[ey, ex]
        cy, cx = np.nonzero(mask)
        ang = (np.degrees(np.arctan2(pts[:, 1] - cy.mean(), pts[:, 0] - cx.mean())) + 22.5) % 360 // 45
        for k, name in enumerate(SECTORS):
            sel = ang == k
            if sel.sum() >= 5:
                i = int(np.argmax(d_line[sel]))
                sides[name] = {"median_px": round(float(np.median(d_line[sel])), 1),
                               "p90_px": round(float(np.percentile(d_line[sel], 90)), 1),
                               "shift": np.median(vec[sel], 0).round(1).tolist(),
                               "worst_at": pts[sel][i].tolist()}
    q = lambda v, p: round(float(np.percentile(v, p)), 1) if len(v) else None  # noqa: E731
    out = {"cols": cols, "rows": rows, "piece_px": n, "coverage": round(1 - uncovered.sum() / n, 4),
           "uncovered_px": int(uncovered.sum()), "spill": round(float((hull & ~mask).sum() / n), 3),
           "folds": folds, "fold_cells": [list(c) for c in fold_cells[:30]], "stretch": round(stretch, 2), "squash": round(squash, 2),
           "seam_to_edge_px": {"median": q(d_line, 50), "p90": q(d_line, 90)},
           "edge_to_seam_px": {"median": q(d_edge, 50), "p90": q(d_edge, 90)},
           "target": ("seam" if seam is not None else "box") + _span_label(vis), "sides": sides}
    issues = []
    if out["coverage"] < 0.99:
        issues.append(f"{out['uncovered_px']} px của mảnh nằm ngoài lưới (không có hình in)")
    if folds:
        issues.append(f"{folds} tam giác lưới bị gập")
    if stretch > 4:  # small cells are fine: the cloth turning away from the camera (foreshortening)
        issues.append(f"ô lưới không đều (ô lớn nhất gấp {stretch:.1f} lần trung vị)")
    med = out["seam_to_edge_px"]["median"]
    if med is not None and med > 4:
        bad = [k for k, v in sides.items() if v["median_px"] > 6]
        issues.append(f"đường may ({out['target']}) lệch mép mảnh {med} px (trung vị; cạnh lệch nhất: {', '.join(bad) or '-'})")
    out["issues"] = issues
    out["ok"] = not issues
    return out


def _tri_index(P: np.ndarray, tris: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """(h, w) int: 1 + the grid triangle under each px of the box at (x0, y0), 0 off the grid."""
    idx = np.zeros((h, w), np.int32)
    for k, t in enumerate(tris):
        cv2.fillConvexPoly(idx, np.round((P[t] - (x0, y0)) * 4).astype(np.int32), k + 1, shift=2)
    return idx


def grid_view(photo: np.ndarray, mask: np.ndarray, points, cols: int, rows: int, seam: np.ndarray | None = None,
              design: np.ndarray | None = None, margin: int = 40, size: int = 1100, vis=1.0,
              box=None) -> tuple[bytes, dict]:
    """The piece with the template laid on it by the grid: `design` (the template's box, e.g. its numbered
    squares, (h, w, 3) uint8) warped onto the piece (strong inside, faint outside), the lattice (every 5th
    line labelled c / r for grid_ops), the seam outline (green), the piece's edge (red), px of the piece the
    grid misses (magenta). Returns the PNG and {box, scale} (photo px = box origin + view px / scale)."""
    H, W = mask.shape
    P = np.asarray(points, np.float64)
    ys, xs = np.nonzero(mask)
    allx = np.concatenate([xs, P[:, 0]]) if len(xs) else P[:, 0]
    ally = np.concatenate([ys, P[:, 1]]) if len(ys) else P[:, 1]
    x0 = int(max(0, np.floor(allx.min()) - margin))
    y0 = int(max(0, np.floor(ally.min()) - margin))
    x1 = int(min(W, np.ceil(allx.max()) + margin))
    y1 = int(min(H, np.ceil(ally.max()) + margin))
    if box is not None:  # a close look at part of the piece
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(W, int(box[2])), min(H, int(box[3]))
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    base = photo[y0:y1, x0:x1].astype(np.float32)
    m = mask[y0:y1, x0:x1]
    tris = printfile.grid_tris(cols, rows)
    st = printfile.grid_st(cols, rows)
    idx = _tri_index(P, tris, x0, y0, bw, bh)
    if design is not None:  # each px's template fraction from its triangle, then the design there
        dh, dw = design.shape[:2]
        A = np.concatenate([P[tris] - (x0, y0), np.ones((len(tris), 3, 1))], 2)  # (T, 3, 3) px -> st per triangle
        ok = np.abs(np.linalg.det(A)) > 1e-9
        Ms = np.zeros((len(tris), 3, 2))
        Ms[ok] = np.linalg.solve(A[ok], st[tris[ok]])
        yy, xx = np.nonzero(idx > 0)
        smap = np.full((bh, bw, 2), -1, np.float32)
        smap[yy, xx] = np.einsum("nk,nkj->nj", np.c_[xx, yy, np.ones(len(xx))], Ms[idx[yy, xx] - 1])
        mx = (smap[..., 0] * (dw - 1)).astype(np.float32)
        my = (smap[..., 1] * (dh - 1)).astype(np.float32)
        warped = cv2.remap(design, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        on = idx > 0
        alpha = np.where(m & on, 0.7, np.where(on, 0.25, 0.0))[..., None]
        base = base * (1 - alpha) + warped * alpha
    else:
        base[~m] *= 0.45
    k = max(1.0, size / max(bw, bh))
    big = cv2.resize(base.clip(0, 255).astype(np.uint8), (round(bw * k), round(bh * k)), interpolation=cv2.INTER_LINEAR)
    miss = m & (idx == 0)
    if miss.any():
        mm = cv2.resize(miss.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        big[mm] = (big[mm] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
    edge = cv2.resize(m.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(big, cnts, -1, (255, 40, 40), 1, cv2.LINE_AA)
    V = (P - (x0, y0)) * k
    G = V.reshape(rows + 1, cols + 1, 2)
    for j in range(rows + 1):
        cv2.polylines(big, [np.round(G[j]).astype(np.int32)], False,
                      (255, 255, 255) if j % 5 else (255, 220, 0), 1, cv2.LINE_AA)
    for i in range(cols + 1):
        cv2.polylines(big, [np.round(G[:, i]).astype(np.int32)], False,
                      (255, 255, 255) if i % 5 else (255, 220, 0), 1, cv2.LINE_AA)
    line = (st_to_photo(P, cols, rows, _polyline(target_st(seam, vis), step=0.002)) - (x0, y0)) * k
    cv2.polylines(big, [np.round(line).astype(np.int32)], True, (0, 200, 70), 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(0, cols + 1, 5):
        p = G[0, i]
        _label(big, f"c{i}", (int(p[0]) - 8, int(p[1]) - 6), font)
    for j in range(0, rows + 1, 5):
        p = G[j, 0]
        _label(big, f"r{j}", (int(p[0]) - 34, int(p[1]) + 4), font)
    return _png(Image.fromarray(big)), {"box": [x0, y0, x1, y1], "scale": round(k, 4)}


def _label(img, text, org, font):
    cv2.putText(img, text, org, font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, 0.45, (255, 220, 0), 1, cv2.LINE_AA)


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=3)
    return buf.getvalue()


# --- step 3: editing a grid ----------------------------------------------------------------------------------------------
def _block_weights(cols: int, rows: int, c0: int, c1: int, r0: int, r1: int, falloff: float) -> np.ndarray:
    """(rows + 1, cols + 1) weights: 1 on the block of nodes [c0..c1] x [r0..r1], falling linearly to 0 over
    `falloff` cells outside it."""
    i = np.arange(cols + 1)[None, :]
    j = np.arange(rows + 1)[:, None]
    dx = np.maximum(0, np.maximum(c0 - i, i - c1))
    dy = np.maximum(0, np.maximum(r0 - j, j - r1))
    d = np.hypot(dx, dy)
    if falloff <= 0:
        return (d == 0).astype(np.float64)
    return np.clip(1 - d / (falloff + 1), 0, 1)


def _block(op: dict, cols: int, rows: int) -> tuple[int, int, int, int]:
    cs = op.get("cols") or [0, cols]
    rs = op.get("rows") or [0, rows]
    c0, c1 = sorted(int(round(v)) for v in (cs[0], cs[-1]))
    r0, r1 = sorted(int(round(v)) for v in (rs[0], rs[-1]))
    return max(0, c0), min(cols, c1), max(0, r0), min(rows, r1)


def _snap_moves(P: np.ndarray, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None,
                block: tuple[int, int, int, int], max_px: float, vis=1.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Where the seam (or a band's box) inside the block should move to land on the piece's edge: for points along
    it, the nearest edge px along the line's normal within max_px. (points st, displacement photo px, found)."""
    c0, c1, r0, r1 = block
    tgt = _polyline(target_st(seam, vis), step=0.004)
    s_lo, s_hi, t_lo, t_hi = c0 / cols, c1 / cols, r0 / rows, r1 / rows
    pad = 0.5 / max(cols, rows)
    sel = (tgt[:, 0] >= s_lo - pad) & (tgt[:, 0] <= s_hi + pad) & (tgt[:, 1] >= t_lo - pad) & (tgt[:, 1] <= t_hi + pad)
    tgt = tgt[sel]
    if len(tgt) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0
    xy = st_to_photo(P, cols, rows, tgt)
    tan = np.gradient(xy, axis=0)
    nrm = np.c_[-tan[:, 1], tan[:, 0]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    h, w = mask.shape
    edge = mask ^ cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ts = np.arange(-max_px, max_px + 0.5, 0.5)
    sts, moves = [], []
    for p, nv, s in zip(xy, nrm, tgt):
        q = np.round(p[None] + ts[:, None] * nv[None]).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        if not ok.any():
            continue
        hit = np.zeros(len(ts), bool)
        hit[ok] = edge[q[ok, 1], q[ok, 0]]
        if not hit.any():
            continue
        t = ts[hit][np.argmin(np.abs(ts[hit]))]
        sts.append(s)
        moves.append(nv * t)
    return np.asarray(sts).reshape(-1, 2), np.asarray(moves).reshape(-1, 2), len(sts)


def _seam_field(cols: int, rows: int, sts: np.ndarray, moves: np.ndarray, iters: int = 400) -> np.ndarray:
    """(n, 2) a smooth displacement of every node from moves measured at seam points (template fractions): the
    nodes near the seam take the moves there (Gaussian mean, by how much seam is near), the rest follow their
    neighbours (Laplace) - the grid's inside bends with its edge instead of kinking where the seam's pull ends."""
    st = printfile.grid_st(cols, rows)
    sig = 1.0 / max(cols, rows)
    k = np.exp(-((st[:, None, :] - sts[None, :, :]) ** 2).sum(-1) / (2 * sig * sig))
    near = k.sum(1)
    fixed = (k @ moves) / np.maximum(near, 1e-9)[:, None]
    c = np.clip(near / (np.percentile(near[near > 1e-6], 90) + 1e-9), 0, 1)[:, None] if (near > 1e-6).any() else near[:, None] * 0
    D = fixed * c
    G = lambda a: a.reshape(rows + 1, cols + 1, 2)  # noqa: E731
    for _ in range(iters):
        A = G(D)
        pad = np.pad(A, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4
        D = c * fixed + (1 - c) * avg.reshape(-1, 2)
    return D


def grid_ops(points, cols: int, rows: int, ops: list[dict], mask: np.ndarray | None = None,
             seam: np.ndarray | None = None, vis=1.0) -> tuple[np.ndarray, list[dict]]:
    """Edit a grid. Each op works on a block of lattice nodes `cols` [c0, c1], `rows` [r0, r1] (inclusive node
    indices, as labelled in grid_view; default all) with a soft `falloff` (cells) round it:
      move   {dx, dy}                     shift the block (photo px)
      affine {scale?, rotate? (deg), dx?, dy?, center? [x, y]}  about the block's centre by default
      snap   {max_px? 30}                 move the block so the seam (a band: its box edge) inside it lands on the
                                          piece's edge (the nearest edge along the seam's normal), smoothly
      smooth {strength? 0.5, edges? false} pull each node toward its neighbours' mean (unkinks a dragged grid);
                                          edges: border nodes too, along the border (corners stay)
      set    {nodes: [[c, r, x, y], ...]} put single nodes exactly at photo px (no falloff)
    Returns the new points and a report per op."""
    P = np.asarray(points, np.float64).copy().reshape(-1, 2)
    report = []
    common = {"op", "cols", "rows", "falloff"}
    known = {"move": {"dx", "dy"}, "affine": {"scale", "rotate", "dx", "dy", "center"}, "snap": {"max_px"},
             "smooth": {"strength", "edges"}, "set": {"nodes"}}
    for op in ops or []:
        kind = str(op.get("op", ""))
        extra = set(op) - common - known.get(kind, set())
        if kind in known and extra:  # a misspelt key would be ignored silently
            raise ValueError(f"{kind}: unknown key(s) {sorted(extra)}; it takes {sorted(known[kind] | common)}")
        c0, c1, r0, r1 = _block(op, cols, rows)
        fall = float(op.get("falloff", 2 if kind != "smooth" else 0))
        wgt = _block_weights(cols, rows, c0, c1, r0, r1, fall).reshape(-1, 1)
        if kind == "move":
            P += wgt * [float(op.get("dx", 0)), float(op.get("dy", 0))]
            report.append({"op": kind, "nodes": int((wgt > 0).sum())})
        elif kind == "affine":
            core = _block_weights(cols, rows, c0, c1, r0, r1, 0).reshape(-1).astype(bool)
            ctr = np.asarray(op.get("center") or P[core].mean(0), np.float64)
            s = float(op.get("scale", 1.0))
            a = np.radians(float(op.get("rotate", 0.0)))
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
            moved = (P - ctr) @ R.T + ctr + [float(op.get("dx", 0)), float(op.get("dy", 0))]
            P = P + wgt * (moved - P)
            report.append({"op": kind, "nodes": int((wgt > 0).sum())})
        elif kind == "snap":
            if mask is None:
                raise ValueError("snap needs the piece's mask")
            sts, mv, found = _snap_moves(P, cols, rows, mask, seam, (c0, c1, r0, r1), float(op.get("max_px", 30)), vis)
            if not found:
                report.append({"op": kind, "found": 0, "note": "no edge within max_px along the seam in this block"})
                continue
            P += wgt * _seam_field(cols, rows, sts, mv)
            report.append({"op": kind, "found": found, "median_shift_px": round(float(np.median(np.hypot(*mv.T))), 1)})
        elif kind == "smooth":
            G = P.reshape(rows + 1, cols + 1, 2)
            avg = G.copy()
            avg[1:-1, 1:-1] = (G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2] + G[1:-1, 2:]) / 4
            if op.get("edges"):  # border nodes: the mean of their two neighbours along the border
                avg[0, 1:-1] = (G[0, :-2] + G[0, 2:]) / 2
                avg[-1, 1:-1] = (G[-1, :-2] + G[-1, 2:]) / 2
                avg[1:-1, 0] = (G[:-2, 0] + G[2:, 0]) / 2
                avg[1:-1, -1] = (G[:-2, -1] + G[2:, -1]) / 2
            st = float(op.get("strength", 0.5))
            P = P + wgt * st * (avg.reshape(-1, 2) - P)
            report.append({"op": kind, "nodes": int((wgt > 0).sum())})
        elif kind == "set":
            n = 0
            for c, r, x, y in op.get("nodes") or []:
                c, r = int(c), int(r)
                if not (0 <= c <= cols and 0 <= r <= rows):
                    raise ValueError(f"set: node c{c} r{r} outside the lattice")
                P[r * (cols + 1) + c] = (float(x), float(y))
                n += 1
            report.append({"op": kind, "nodes": n})
        else:
            raise ValueError(f"op: move | affine | snap | smooth | set (got {kind!r})")
    return P, report



# --- scores 0..100 per build step, with what still fails (the app shows them; the agent reads the same numbers) ------
PASS = 90  # a step or piece at or over this passes (the user: > 90 everywhere)


def _clamp(x: float) -> int:
    return int(round(min(100.0, max(0.0, x))))


def score_white(c: dict) -> dict:
    """Step 1 from white_check: lined up with the photo, colour / print marks left."""
    sc = 100.0
    if not c.get("aligned", True):
        sc -= 40
    sc -= 400 * max(0.0, c.get("colour_left", 0) - 0.005) + 300 * max(0.0, c.get("marks_left", 0) - 0.01)
    issues = list(c.get("issues") or [])
    return {"score": _clamp(sc), "ok": bool(c.get("ok")) and bool(sc >= PASS), "issues": issues}


SPLIT_KINDS = {"bleed": "màu mảnh tràn sang mảnh khác", "jagged": "viền răng cưa", "ragged": "đường giáp mảnh nham nhở", "cloth_out": "vải sát mép chưa có mảnh", "wall_in": "tường / da sát mép bị tính là mảnh", "off_seam": "đường giáp lệch đường chỉ", "nick": "khía / gai 1-2 px ở viền",
               "wavy": "đường giáp gợn sóng", "island": "mảnh lẻ tách rời",
               "uneven": "bo (cổ / tay / gấu) rộng không đều", "off_edge": "viền mảnh lệch mép thật",
               "fringe": "viền sót", "skin_in": "lấn vào da", "uncovered": "chỗ áo chưa có mảnh"}


def score_split(c: dict, garment_px: int) -> dict:
    """Step 2 from split_check: flagged px against 1% of the garment (all flagged = 0)."""
    flagged = c.get("flagged_px", 0)
    sc = 100 * (1 - flagged / max(1.0, 0.01 * garment_px))
    issues = [f"{SPLIT_KINDS.get(k, k)}: {n} px" for k, n in sorted((c.get("by_kind") or {}).items(), key=lambda kv: -kv[1]) if n]
    issues += [f"vùng {t['box']} (điểm lỗi {t['score']:.0f})" for t in (c.get("top") or [])[:5]]
    return {"score": _clamp(sc), "ok": bool(sc >= PASS), "issues": issues}


def print_defects(m: np.ndarray, uv: np.ndarray, on: np.ndarray) -> dict | None:
    """Where a piece's print goes wrong, per pixel (masks the size of `uv`): flip (the print turns over - a mirror),
    tear (it jumps > 6x the usual change to the next pixel - a smear or a cut), squeezed / stretched (a spot's area
    under a quarter / over 4x the piece's usual). `m` (g, g, 2) the design map over the piece's uv (canvas points),
    `uv` (h, w, 2) each pixel's uv, `on` (h, w) the piece's pixels. None when the piece is too small to measure."""
    g = m.shape[0]
    valid = on & ~np.isnan(uv[..., 0])
    if valid.sum() < 50:
        return None
    u = np.nan_to_num(uv[..., 0]) * (m.shape[1] - 1)
    v = np.nan_to_num(uv[..., 1]) * (g - 1)
    st = cv2.remap(m, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    k = 2  # over 2 px: a pixel's own rounding is no flip
    dx = st[:-k, k:] - st[:-k, :-k]
    dy = st[k:, :-k] - st[:-k, :-k]
    ok = valid[:-k, :-k] & valid[:-k, k:] & valid[k:, :-k]
    ok &= cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)[:-k, :-k]  # not the cut edge
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    out = {name: np.zeros(on.shape, bool) for name in ("flip", "tear", "squeezed", "stretched")}
    out["valid"] = valid
    if not ok.any():
        return out
    md = float(np.median(det[ok]))
    sign = np.sign(md) or 1.0
    step = np.maximum(np.hypot(*dx.transpose(2, 0, 1)), np.hypot(*dy.transpose(2, 0, 1)))
    med = float(np.median(step[ok])) or 1e-9
    area = np.abs(det)
    mid = abs(md) or 1e-12
    out["flip"][:-k, :-k] = ok & (det * sign < -0.1 * mid)
    out["tear"][:-k, :-k] = ok & (step > 6 * med)
    out["squeezed"][:-k, :-k] = ok & (area < mid / 4)
    out["stretched"][:-k, :-k] = ok & (area > mid * 4)
    return out


def print_field(m: np.ndarray, uv: np.ndarray, on: np.ndarray) -> dict:
    """How a piece prints, in numbers (print_defects counted): piece_px, flip_px, tear_px, squeezed_px,
    stretched_px."""
    d = print_defects(m, uv, on)
    if d is None:
        return {"piece_px": int((on & ~np.isnan(uv[..., 0])).sum()), "flip_px": 0, "tear_px": 0}
    return {"piece_px": int(d["valid"].sum()), "flip_px": int(d["flip"].sum()), "tear_px": int(d["tear"].sum()),
            "squeezed_px": int(d["squeezed"].sum()), "stretched_px": int(d["stretched"].sum())}


DEFECT_COLORS = {"flip": (255, 0, 255), "tear": (255, 0, 0), "squeezed": (0, 140, 255), "stretched": (255, 200, 0)}


def defect_clusters(masks: dict, min_px: int = 12, gap: int = 9) -> list[dict]:
    """Photo-sized defect masks grouped into numbered spots, worst first: {n, box [x0, y0, x1, y1], <kind>_px}."""
    union = np.zeros(next(iter(masks.values())).shape, np.uint8)
    for k in DEFECT_COLORS:
        union |= masks[k].astype(np.uint8)
    grown = cv2.dilate(union, np.ones((gap, gap), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        sel = lab[y:y + h, x:x + w] == i
        counts = {f"{k}_px": int((masks[k][y:y + h, x:x + w] & sel).sum()) for k in DEFECT_COLORS}
        tot = sum(counts.values())
        if tot < min_px:
            continue
        # a flip or a tear shows; a squeezed / stretched spot only matters when large
        weight = 3 * (counts["flip_px"] + counts["tear_px"]) + counts["squeezed_px"] + counts["stretched_px"]
        out.append({"box": [int(x), int(y), int(x + w), int(y + h)], **counts, "_w": weight})
    out.sort(key=lambda c: -c["_w"])
    for i, c in enumerate(out, 1):
        c.pop("_w")
        c["n"] = i
    return out


def score_grid(c: dict) -> dict:
    """Step 3, one piece, from grid_check: coverage, seam on the edge, and how the print comes out on the piece's
    pixels (flips, tears: what shows); the lattice's own folds count a little (off the print they do not show)."""
    med = (c.get("seam_to_edge_px") or {}).get("median") or 0
    pr = c.get("print") or {}
    n = max(1, pr.get("piece_px") or c.get("piece_px") or 1)
    bad = (pr.get("flip_px", 0) + pr.get("tear_px", 0)) / n
    warp = (pr.get("squeezed_px", 0) + pr.get("stretched_px", 0)) / n
    sc = 100.0
    sc -= 1500 * max(0.0, 0.99 - c.get("coverage", 1))
    sc -= 150 * max(0.0, warp - 0.02)  # more than 2% of the piece squeezed / stretched 4x
    measured = "flip_px" in pr  # the print itself was measured: the lattice's folds / uneven cells are only a hint
    sc -= 3000 * bad
    sc -= 4 * max(0.0, med - 3)
    sc -= 0.5 * max(0.0, ((c.get("seam_to_edge_px") or {}).get("p90") or 0) - 10)
    # one side far off (the neckline 60 px low) hides in the median of the whole seam: the worst side counts too
    side, worst = max(((k, v.get("median_px", 0)) for k, v in (c.get("sides") or {}).items()),
                      key=lambda kv: kv[1], default=(None, 0))
    sc -= min(40.0, 2.5 * max(0.0, worst - 4))
    if not measured:
        sc -= min(15, 1.5 * c.get("folds", 0)) + 8 * max(0.0, c.get("stretch", 1) - 4)
    issues = [i for i in (c.get("issues") or []) if not (measured and ("tam giác lưới bị gập" in i or "ô lưới không đều" in i))]
    if worst > 4:
        issues.append(f"cạnh {side}: đường may lệch mép {worst:.0f} px")
    if warp > 0.02:
        issues.append(f"bản in bị bóp / giãn quá 4 lần ở {warp:.0%} mảnh (bóp {pr.get('squeezed_px', 0)} px, "
                      f"giãn {pr.get('stretched_px', 0)} px)")
    if pr.get("flip_px"):
        issues.append(f"bản in bị lật (soi gương) ở {pr['flip_px']} px của mảnh")
    if pr.get("tear_px"):
        issues.append(f"bản in bị kéo rách / nhoè ở {pr['tear_px']} px")
    return {"score": _clamp(sc), "ok": bool(sc >= PASS and bad < 0.001 and c.get("coverage", 1) >= 0.985),
            "issues": issues}
