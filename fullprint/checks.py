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
def _fill_holes(m: np.ndarray) -> np.ndarray:
    filled = m.astype(np.uint8).copy()
    ff = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    for x, y in [(x, y) for x in range(0, m.shape[1], 8) for y in (0, m.shape[0] - 1)] + \
                [(x, y) for y in range(0, m.shape[0], 8) for x in (0, m.shape[1] - 1)]:
        if filled[y, x] == 0:  # flood the outside from the frame; what stays unreached is a hole
            cv2.floodFill(filled, ff, (x, y), 2)
    return filled != 2


def changed_garment(original: np.ndarray, white: np.ndarray, min_frac: float = 0.1) -> np.ndarray | None:
    """Where step 1 changed the photo (a coloured garment turned white): the biggest changed patch, closed and its
    holes filled (a print left unchanged inside counts as garment). None when hardly anything changed (the garment
    was white already) - then white_garment. A light grey backdrop beside white cloth in shade broke the
    silhouette (b9b8: half the body missing)."""
    d = np.abs(original.astype(np.int16) - white.astype(np.int16)).max(2) > 30
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    d_open = d.astype(bool)
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(d, connectivity=4)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < min_frac * d.size:
        return None
    g = _fill_holes(cc == big)
    # a hand / arm lying over the garment is a hole of unchanged skin: not garment (a print left is no skin tone)
    hsv = cv2.cvtColor(white, cv2.COLOR_RGB2HSV)
    skin = (((hsv[..., 0] <= 25) | (hsv[..., 0] >= 170)) & (hsv[..., 1] >= 40) & (hsv[..., 1] <= 190)
            & (hsv[..., 2] > 50))
    same = np.abs(original.astype(np.int16) - white.astype(np.int16)).max(2) <= 30
    off = cv2.morphologyEx((skin & same).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    g = g & ~cv2.dilate(off.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    # unchanged px the 31 px close bridged in from OUTSIDE the changed patch (reached from the frame without crossing
    # a changed px): the backdrop between an arm hanging close to the body (gen0029, a green park: 21k px, "2.8%
    # colour left" on a clean white sweat, white 91 until step 2's map took over). A print left on the garment is a
    # hole enclosed by changed px, never reached from outside: it stays counted
    outside = ~_fill_holes(d_open)
    return g & ~(outside & same)


def white_garment(white: np.ndarray, subject: np.ndarray | None = None) -> np.ndarray:
    """Where the white garment is on step 1's picture before step 2 made a panel map: the biggest patch of light,
    colourless px (inside `subject`, the photo's non-backdrop px), its holes filled and closed so a print left
    inside is counted as garment. The plain silhouette also takes the skin, hair and trousers (a fresh mockup's
    check failed with "30% colour left" on a clean white tee)."""
    lab = cv2.cvtColor(white, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    m = (chroma < 10) & (lab[..., 0] > 120)
    if subject is not None:
        m &= subject.astype(bool)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n <= 1:
        return np.zeros(m.shape, bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    g = (cc == big).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    return _fill_holes(g)


def white_check(original: np.ndarray, white: np.ndarray, garment: np.ndarray | None = None,
                labels: np.ndarray | None = None) -> dict:
    """original, white: (H, W, 3) uint8 at one size; garment: (H, W) bool where the garment is (the split's mask
    if there is one, else the white photo's silhouette). Numbers + a verdict list (empty = good)."""
    from fullprint.steps import normalize as nz
    _silhouette = nz._silhouette

    a, b = Image.fromarray(original), Image.fromarray(white)
    ok, _, info = nz.align(a, b)
    # step 1 accepts a picture through the same fallbacks (a print over the whole garment changes most edges: the
    # edge ECC may not even converge, gen0018 paisley hoodie, cc 0 on a white photo that lines up); the check must
    # judge it the same way, not fail what the step kept
    for fb in (nz.align_silhouette, nz.align_backdrop, nz.align_unprinted):
        if ok:
            break
        ok2, _, more = fb(a, b)
        info = {**info, **more}
        ok = ok2
    g = garment if garment is not None else changed_garment(original, white)
    if g is None:
        g = white_garment(white, _silhouette(b).astype(bool))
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
    # thin too (a print line is a few px wide): a fold's or a seam's soft shadow counted 1-3.6% on clean white
    # garments before step 2 had a panel map to leave the seams out (da6b, b9b8, 69f8); thin: <= 0.6%
    thin = (cv2.GaussianBlur(L, (0, 0), 2) - L) > 12
    marks = float((((smooth - L) > 22) & thin & gm).sum() / max(1, int(gm.sum())))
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
def _piece_of(labels: np.ndarray) -> np.ndarray:
    """Each px's piece: its own label, off the garment the nearest piece's (a flagged px just outside a border
    belongs to the piece whose border it is)."""
    from scipy.ndimage import distance_transform_edt
    if not (labels > 0).any():
        return labels
    _, (iy, ix) = distance_transform_edt(labels == 0, return_indices=True)
    return labels[iy, ix]


SPLIT_PIECE_MIN = 40  # px: the least a piece's budget of flagged px
SPLIT_PIECE_EDGE = 0.35  # a piece's budget at least this share of its border px: a thin band (collar, cuff) is
# nearly all border, 1% of its area alone failed it for 4 jagged px (passing = flagged under 10% of the budget)


def split_summary(found: list[dict], labels: np.ndarray, maps: dict | None = None) -> dict:
    """The pixel harness's issues summed up, with the panels found and their size. With `maps` (every defect
    kind's px over the whole map) the flagged px are all counted - the k worst boxes alone left a map with many
    small faults passing - and split per piece ({piece: {px, flagged, by_kind}})."""
    from fullprint.layers import NAMES

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    name = lambda i: NAMES[i - 1] if 0 < i <= len(NAMES) else str(i)  # noqa: E731
    panels = {name(i): int(c) for i, c in zip(ids, counts)}
    kinds: dict[str, int] = {}
    pieces: dict[str, dict] = {}
    if maps:
        own = _piece_of(labels)
        anyf = np.zeros(labels.shape, bool)
        for k, m in maps.items():
            m = np.asarray(m, bool)
            if not m.any():
                continue
            kinds[k] = int(m.sum())
            anyf |= m
            for i, c in zip(*np.unique(own[m], return_counts=True)):
                if i > 0:
                    pc = pieces.setdefault(name(int(i)), {"by_kind": {}})
                    pc["by_kind"][k] = int(c)
        for i, c in zip(*np.unique(own[anyf], return_counts=True)):
            if i > 0:
                pieces.setdefault(name(int(i)), {"by_kind": {}})["flagged"] = int(c)
        edge = np.zeros(labels.shape, bool)
        edge[:-1] |= labels[:-1] != labels[1:]
        edge[1:] |= labels[1:] != labels[:-1]
        edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
        edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
        ei, ec = np.unique(labels[edge & (labels > 0)], return_counts=True)
        border = {name(int(i)): int(c) for i, c in zip(ei, ec)}
        for p, n in panels.items():
            pc = pieces.setdefault(p, {"by_kind": {}})
            pc["px"] = n
            pc["border"] = border.get(p, 0)
            pc.setdefault("flagged", 0)
        px = int(anyf.sum())
    else:
        for f in found:
            for k, v in (f.get("kinds") or {}).items():
                kinds[k] = kinds.get(k, 0) + int(v)
        px = sum(kinds.values())
    return {"panels": panels, "issues": len(found), "flagged_px": px, "by_kind": kinds, "ok": px < 400,
            "pieces": pieces,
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


BUNCH_SHARE = 0.05  # two neighbouring lattice nodes closer than this x the median spacing: bunched together


def dart_nodes(dart: dict | None, cols: int, rows: int) -> np.ndarray | None:
    """(rows + 1, cols + 1) bool: the lattice nodes inside a cap's dart notch (box fractions) - the notch is sewn
    shut, its nodes all land on the centre seam and sit together by design, not bunched."""
    if not dart:
        return None
    from fullprint import printfile
    tri = np.array([dart["apex"], dart["a"], dart["b"]], np.float32)
    st = printfile.lattice_open(printfile.grid_st(cols, rows), dart)  # (none since the lattice is laid shut)
    ins = np.array([cv2.pointPolygonTest(tri, (float(x), float(y)), True) > 1e-4 for x, y in st])
    return ins.reshape(rows + 1, cols + 1)


def _off_dart(line: np.ndarray, dart: dict | None, near: float = 0.02) -> np.ndarray:
    """bool per point of a seam line (box fractions): not on the dart's two sides (they meet inside the piece, at its
    centre seam - no edge to find there)."""
    if not dart or not len(line):
        return np.ones(len(line), bool)
    keep = np.ones(len(line), bool)
    for p0, p1 in dart.get("sides") or []:
        A = np.asarray(p0, np.float64)
        d = np.asarray(p1, np.float64) - A
        u = np.clip(((line - A) @ d) / max(float(d @ d), 1e-12), 0, 1)
        keep &= np.hypot(*(line - (A + u[:, None] * d)).T) > near
    return keep


def bunched_nodes(points, cols: int, rows: int, share: float = BUNCH_SHARE, skip=None) -> int:
    """Lattice nodes that sit on (nearly) the same px as a neighbour along a row or a column - the lattice bunched or
    fanned into one point (gen0011 F: the right column on one hem corner). On and off the piece alike: the editor
    shows every node, and a saved lattice keeps them."""
    m = bunched_mask(points, cols, rows, share)
    return int((m & ~skip).sum() if skip is not None else m.sum())


def bunched_at(points, cols: int, rows: int, share: float = BUNCH_SHARE, limit: int = 40, skip=None) -> list:
    """Where the bunched nodes are: [{c, r, x, y}] (grid_edit takes c / r) - an agent can not fix what it can not
    find (b9b8c0de0002 R: "always 6 bunched nodes, the tool does not say where")."""
    m = bunched_mask(points, cols, rows, share)
    if skip is not None:
        m = m & ~skip
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    return [{"c": int(c), "r": int(r), "x": round(float(G[r, c, 0]), 1), "y": round(float(G[r, c, 1]), 1)}
            for r, c in zip(*np.nonzero(m))][:limit]


def bunched_mask(points, cols: int, rows: int, share: float = BUNCH_SHARE) -> np.ndarray:
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    dh = np.hypot(*np.moveaxis(np.diff(G, axis=1), -1, 0))
    dv = np.hypot(*np.moveaxis(np.diff(G, axis=0), -1, 0))
    med = float(np.median(np.r_[dh.ravel(), dv.ravel()])) or 1.0
    bad = np.zeros((rows + 1, cols + 1), bool)
    th = share * med
    bad[:, :-1] |= dh < th
    bad[:, 1:] |= dh < th
    bad[:-1] |= dv < th
    bad[1:] |= dv < th
    return bad


NECK_SKIP = 0.02  # the rows hugging the neckline's curve right at its bottom: not measured
NECK_BAND = 0.12  # the rows just below the neckline's bottom (share of the box's height) measured
NECK_BASE = (0.2, 0.45)  # ... against the rows this far below it (the chest)
NECK_PULL_FAIL = 0.03  # a row under the neck bowing up more than the chest's rows by this share of the body's width
NECK_SAG_FAIL = 0.04  # a FRONT's rows under the neck sagging (U round the neckline) more than the chest's rows by this
# share: seen from about eye level a row nearer the eye bends less, never more (striped design, 2026-12-09: dfe27
# -0.074, gen0029 -0.051, cfe0c0 -0.042, 9129 -0.047 stripes hug the collar; level rows gen0021 -0.007, gen0025
# -0.017, gen0022 -0.031). Backs are left out: gen0012 B -0.043 looks level (a back neck is shallow).


def _row_bow(G: np.ndarray, mask: np.ndarray, r: int, u=None) -> tuple[float, float, list, float, float] | None:
    """Lattice row r: how far its middle nodes lie above the chord between its first and last node on the piece (px,
    + = up), the row's length on the piece, the middle point, and the middle's height above each END on its own
    (min, max of the two) measured square to direction `u` (the chest rows' chord; default this row's chord)."""
    h, w = mask.shape
    P = G[r]
    xi = np.clip(np.round(P).astype(int), 0, (w - 1, h - 1))
    idx = np.flatnonzero(mask[xi[:, 1], xi[:, 0]])
    if len(idx) < 5:
        return None
    a, b = P[idx[0]], P[idx[-1]]
    d = b - a
    ln = float(np.hypot(*d))
    if ln < 1e-6:
        return None
    nrm = np.array([d[1], -d[0]]) / ln  # the chord's normal, up when the row runs left to right
    full = float(np.hypot(*(P[idx[-1]] - P[idx[0]])))
    mid = (len(G[r]) - 1) / 2
    cen = idx[np.abs(idx - mid) <= max(1, len(G[r]) // 8)]
    if not len(cen):
        return None
    n2 = nrm if u is None else np.array([u[1], -u[0]]) / max(1e-6, float(np.hypot(*u)))
    m = np.median(P[cen], 0)
    ha, hb = float((m - a) @ n2), float((m - b) @ n2)
    return (float(np.median((P[cen] - a) @ nrm)), full, P[cen[len(cen) // 2]].round().tolist(),
            min(ha, hb), max(ha, hb))


def neck_pull(points, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None) -> dict | None:
    """A body's rows right under the neckline bowed up in the middle, more than the chest's rows bow: the template's
    deep neckline pinned on a shallower photo neck pulled the middle up (F42 tall, reaching the collar), where a front
    view's short shoulders should squeeze the rows ABOVE the neck's bottom instead (the person, gen0023 / dfe2).
    The middle is measured against EACH end of the row, square to the chest rows' direction: a pull lifts it above
    both ends (share = the smaller; sag_share is still against the end-to-end chord). One end dropping with a
    sloping shoulder is neither (gen0040 F, the person's level grid: its F40 tilted down to the left read as a 22 px
    pull against the end-to-end chord, scored 52).
    {share, sag_share (of the body's width), px, base_px, at}; None when there is no neckline to measure."""
    if seam is None or len(seam) < 8:
        return None
    S = np.asarray(seam, np.float64)
    top = S[(np.abs(S[:, 0] - 0.5) < 0.1) & (S[:, 1] < 0.45), 1]
    if not len(top):
        return None
    tnb = float(top.max())
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    near_r = [r for r in range(rows + 1) if tnb + NECK_SKIP < r / rows <= tnb + NECK_BAND]
    base_r = [r for r in range(rows + 1) if NECK_BASE[0] <= r / rows - tnb <= NECK_BASE[1]]
    h, w = mask.shape
    dirs = []
    for r in base_r:  # the chest rows' direction: a body leaning tilts every row, no bow
        xi = np.clip(np.round(G[r]).astype(int), 0, (w - 1, h - 1))
        idx = np.flatnonzero(mask[xi[:, 1], xi[:, 0]])
        if len(idx) >= 5:
            dv = G[r, idx[-1]] - G[r, idx[0]]
            dirs.append(dv / max(1e-6, float(np.hypot(*dv))))
    if not dirs:
        return None
    u = np.median(dirs, 0)
    near = [x for x in (_row_bow(G, mask, r, u) for r in near_r) if x is not None]
    base = [x for x in (_row_bow(G, mask, r, u) for r in base_r) if x is not None]
    if not near or not base:
        return None
    width = float(np.median([x[1] for x in base]))
    b0 = float(np.median([x[3] for x in base]))
    bow, _, at, _, _ = max(near, key=lambda x: x[3] - b0)
    pull = max(x[3] for x in near) - b0
    # a sag stays judged against the end-to-end chord (its thresholds were set on it, neck_sag)
    sag = max(x[0] for x in near) - float(np.median([x[0] for x in base]))
    return {"share": round(pull / max(width, 1.0), 3), "sag_share": round(sag / max(width, 1.0), 3),
            "px": round(pull, 1), "sag_px": round(sag, 1), "base_px": round(b0, 1),
            "at": max(near, key=lambda x: x[3])[2]}


SHOULDER_WING_FAIL = 0.06  # a FRONT's shoulder rows (above the neck's bottom) rising toward the shoulder's tip by this
# share of the body's width more than the chest's row there (striped design 2026-12-09: dfe27 0.096, cfe0 0.063,
# 9129 0.067 a gull wing round the collar; level gen0021 0.037, gen0025 0.031, dfe2c0 0.051)
WING_CHEST = 0.3  # the chest row compared: this share of the body's height under the neck's bottom


def shoulder_wing(points, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None) -> dict | None:
    """The rows beside the neck (from the top down to the neckline's bottom: each cut in two by the neck) rising from
    their inner end (at the neck) to their outer end (the shoulder / armhole), more than the chest's row rises
    between the same x: a gull wing round the collar, where a front view's shoulder rows lie level or slope down
    with the shoulders. {share (of the body's width), px, at (row, photo point)}; None without a neckline."""
    if seam is None or len(seam) < 8:
        return None
    S = np.asarray(seam, np.float64)
    top = S[(np.abs(S[:, 0] - 0.5) < 0.1) & (S[:, 1] < 0.45), 1]
    if not len(top):
        return None
    tnb = float(top.max())
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    h, w = mask.shape

    def on(r):
        xi = np.clip(np.round(G[r]).astype(int), 0, (w - 1, h - 1))
        return np.flatnonzero(mask[xi[:, 1], xi[:, 0]])
    rc = int(round((tnb + WING_CHEST) * rows))
    if not 0 <= rc <= rows:
        return None
    ic = on(rc)
    if len(ic) < 6:
        return None
    o = np.argsort(G[rc, ic, 0])
    cx, cy = G[rc, ic, 0][o], G[rc, ic, 1][o]
    width = float(cx[-1] - cx[0])
    if width < 1:
        return None
    mid = (cx[0] + cx[-1]) / 2
    best = {"share": 0.0, "px": 0.0, "at": None}
    for r in range(1, rows):
        if not 0.02 < r / rows < tnb - 0.01:
            continue
        idx = on(r)
        for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []:
            if len(seg) < 3:
                continue
            P = G[r, seg]
            inner, outer = (P[-1], P[0]) if P[:, 0].mean() < mid else (P[0], P[-1])
            rise = float((inner[1] - outer[1]) - (np.interp(inner[0], cx, cy) - np.interp(outer[0], cx, cy)))
            if rise / width > best["share"]:
                best = {"share": round(rise / width, 3), "px": round(rise, 1), "at": [r, outer.round().tolist()]}
    return best


ROW_EVEN_FAIL = 1.3  # a body's rows this many times taller in one half (top / bottom) than in the other (8 good
# samples 1.02-1.14, gen0030 B 1.45)
ROW_EVEN_SKIP = 0.15  # the top share of the body's rows (shoulders, foreshortened) left out


def row_even(points, cols: int, rows: int, mask: np.ndarray) -> dict | None:
    """A body's rows down its middle columns: the template's rows are one height, a front / back view of a torso keeps
    them near one height too. Rows twice as tall under the neck as near the hem (the armpit pinned low, gen0030 B:
    ~140 px rows down to the armpits, ~80 px to the hem) passed every check (99). {ratio (the taller half's median
    row height / the shorter half's), top_px, bottom_px}; None when too few rows lie on the piece."""
    h, w = mask.shape
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    mid = cols // 2
    from fullprint import printfile
    th = np.maximum(np.diff(printfile.grid_st(cols, rows)[::cols + 1, 1]), 1e-9)  # a saved grid's own row heights
    th = th / th.mean()
    hs = []
    for c in range(max(0, mid - 2), min(cols, mid + 2) + 1):
        P = G[:, c]
        xi = np.clip(np.round(P).astype(int), 0, (w - 1, h - 1))
        on = mask[xi[:, 1], xi[:, 0]]
        idx = np.flatnonzero(on)
        if len(idx) < 8:
            continue
        r0, r1 = idx[0], idx[-1]
        r0 = r0 + int(round(ROW_EVEN_SKIP * (r1 - r0)))
        d = np.hypot(*np.diff(P[r0:r1 + 1], axis=0).T) / th[r0:r1]
        if len(d) < 6:
            continue
        hs.append(d)
    if not hs:
        return None
    n = min(len(d) for d in hs)
    D = np.median(np.stack([d[:n] for d in hs]), axis=0)
    half = n // 2
    top, bot = float(np.median(D[:half])), float(np.median(D[half:]))
    if min(top, bot) < 1e-6:
        return None
    return {"ratio": round(max(top, bot) / min(top, bot), 2), "top_px": round(top, 1), "bottom_px": round(bot, 1)}


COL_FORM_FAIL = 0.85  # a body's side cells this wide against its middle ones or more: printed flat (person's grids
# 0.29-0.66, the machine's cylinder fit 0.46-0.77, the flat fit before it 1.03-1.15)
COL_FORM_ROWS = (0.5, 0.85)  # the body's rows judged (shares of its rows on the piece): below the armpits, above the hem
COL_FORM_SIDE = 0.12  # the share of each row's cells at either end counted as the sides


def col_form(points, cols: int, rows: int, mask: np.ndarray) -> dict | None:
    """A torso seen front / back is a cylinder: the cloth turns away toward the sides, so the template's columns
    narrow there (the person, 2026-12-10: "thân và 2 bên ... hẹp dần về phía sát 2 bên để tạo hình khối 3d"; their
    grids 25 px in the middle, 5-10 px at the sides). A grid spreading them evenly prints the body flat while every
    seam check passes. {ratio (the side cells' mean width / the middle ones' median, per row, median over the rows),
    rows}; None when too few rows lie across the piece."""
    h, w = mask.shape
    G = np.asarray(points, np.float64).reshape(rows + 1, cols + 1, 2)
    on_rows = [r for r in range(rows + 1)
               if mask[np.clip(np.round(G[r, :, 1]).astype(int), 0, h - 1),
                       np.clip(np.round(G[r, :, 0]).astype(int), 0, w - 1)].sum() >= 4]
    if len(on_rows) < 6:
        return None
    a, b = on_rows[0], on_rows[-1]
    from fullprint import printfile
    tw = np.diff(printfile.grid_st(cols, rows)[:cols + 1, 0])
    out = []
    for r in range(a + int(COL_FORM_ROWS[0] * (b - a)), a + int(COL_FORM_ROWS[1] * (b - a)) + 1):
        P = G[r]
        xi = np.clip(np.round(P).astype(int), 0, (w - 1, h - 1))
        on = mask[xi[:, 1], xi[:, 0]]
        # each cell's photo width over its template width (a saved grid's own `us` spacing, not an even lattice), and
        # only the longest run of neighbouring cells lying on the piece: a pocket / a cord cutting the row must not
        # join cells that are not neighbours
        wd = np.hypot(*np.diff(P, axis=0).T) / np.maximum(tw, 1e-9)
        ok = on[:-1] & on[1:]
        idx = np.flatnonzero(ok)
        if len(idx) < 8:
            continue
        # position in the row's on-piece extent, not in a list of valid cells: a pocket / a cord hole across the middle
        # leaves the side cells where they are (they were joined to a middle cell, a "side" that was not one)
        lo, hi = idx[0], idx[-1] + 1
        span = hi - lo
        n = max(1, int(COL_FORM_SIDE * span))
        sd = np.concatenate([wd[lo:lo + n][ok[lo:lo + n]], wd[hi - n:hi][ok[hi - n:hi]]])
        md = wd[lo + int(0.3 * span):lo + int(0.7 * span) + 1][ok[lo + int(0.3 * span):lo + int(0.7 * span) + 1]]
        if len(sd) < 2 or len(md) < 3:
            continue
        mid = float(np.median(md))
        if mid > 1e-6:
            out.append(float(sd.mean()) / mid)
    if len(out) < 3:
        return None
    return {"ratio": round(float(np.median(out)), 2), "rows": len(out)}


HOOD_NECK_WIDE = 1.3  # under a hood: the neckline this many times wider (to the armpits' width) than the template's


def hood_neck(points, cols: int, rows: int, seam: np.ndarray | None, box_wh) -> dict | None:
    """A body under a hood: the neckline (where the hood is sewn on) sits inside the hood, out of sight, as wide as
    the template's neck at the body's scale. Pinned on the hood's edge it is drawn out as wide as that edge and the
    rows under it pulled up along its slant (the person, 2026-12-08). {wide: neck width / armpits' width on the photo
    against the template's, neck_px, at}; None without a neckline."""
    if seam is None or len(seam) < 8 or not box_wh:
        return None
    from fullprint import printfile
    w, h = float(box_wh[0]), float(box_wh[1])
    tl = printfile._template_loop(np.asarray(seam, np.float64) * (w, h), (0, 0, w, h))
    lt = printfile._body_landmarks_template(tl) if tl is not None else None
    if lt is None:
        return None
    keys = ("neckL", "neckR", "armpitL", "armpitR")
    T = np.array([tl[lt[k]] for k in keys])
    Q = st_to_photo(points, cols, rows, T / (w, h))
    t_ratio = np.hypot(*(T[0] - T[1])) / max(np.hypot(*(T[2] - T[3])), 1e-9)
    p_ratio = np.hypot(*(Q[0] - Q[1])) / max(np.hypot(*(Q[2] - Q[3])), 1e-9)
    return {"wide": round(float(p_ratio / max(t_ratio, 1e-9)), 2), "neck_px": round(float(np.hypot(*(Q[0] - Q[1]))), 1),
            "at": ((Q[0] + Q[1]) / 2).round().tolist()}


def grid_check(points, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None = None,
               vis=1.0, covered: np.ndarray | None = None, body: bool = False, hood: bool = False,
               box_wh=None, dart: dict | None = None, front: bool = False,
               under: np.ndarray | None = None) -> dict:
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
    st_line = _polyline(target_st(seam, vis), step=0.002)
    st_line = st_line[_off_dart(st_line, dart)]  # a dart's sides are sewn into the centre seam: no edge there
    line = st_to_photo(P, cols, rows, printfile.lattice_open(st_line, dart, inverse=False))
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
    if under is not None and under.any():  # past the edge, under a piece hanging over this one: out of sight
        keep[keep] = ~(under[li[keep, 1], li[keep, 0]] & ~mask[li[keep, 1], li[keep, 0]])
    sides, d_line, d_edge = {}, np.zeros(0), np.zeros(0)
    if edge.any() and keep.any():
        dist, lab = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(edge)  # label k (1-based) = the k-th zero px in row-major order
        order = np.zeros(lab.max() + 1, np.int64)
        order[lab[zy, zx]] = np.arange(len(zx))
        pts = li[keep]
        d_line = dist[pts[:, 1], pts[:, 0]]
        # the seam a few px OUT of the piece is the seam allowance: the print past the edge is cut off unseen and the
        # piece is printed to its edge (gen0027 R, the person's grid laid by eye 3-6 px out round the sleeve's form).
        # Inside the piece it is not: the template's edge prints on the cloth
        out_ = ~mask[pts[:, 1], pts[:, 0]]
        d_line = np.where(out_, np.maximum(0.0, d_line - SEAM_OUT_TOL), d_line)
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
    run = worst_run(d_line, pts if len(d_line) else None)
    if run:
        sides["run"] = run
    out = {"cols": cols, "rows": rows, "piece_px": n, "coverage": round(1 - uncovered.sum() / n, 4),
           "uncovered_px": int(uncovered.sum()), "spill": round(float((hull & ~mask).sum() / n), 3),
           "folds": folds, "fold_cells": [list(c) for c in fold_cells[:30]], "stretch": round(stretch, 2), "squash": round(squash, 2),
           "seam_to_edge_px": {"median": q(d_line, 50), "p90": q(d_line, 90)},
           "edge_to_seam_px": {"median": q(d_edge, 50), "p90": q(d_edge, 90)},
           "target": ("seam" if seam is not None else "box") + _span_label(vis), "sides": sides,
           "bunched": bunched_nodes(P, cols, rows, skip=dart_nodes(dart, cols, rows))}
    issues = []
    if body:
        npl = neck_pull(P, cols, rows, mask, seam)
        if npl:
            out["neck_pull"] = npl
            if npl["share"] > NECK_PULL_FAIL:
                issues.append(f"hàng dưới đáy cổ bị kéo vồng lên {npl['px']:.0f} px quanh {npl['at']} (neck_pull): "
                              "vai nhìn trước phải bóp các hàng TRÊN đáy cổ, không kéo phần dưới cổ lên")
            if front:
                npl["front"] = True
                if npl["sag_share"] < -NECK_SAG_FAIL:
                    issues.append(f"hàng dưới đáy cổ võng xuống ôm theo đường cổ {-npl['sag_px']:.0f} px quanh {npl['at']} "
                                  "(neck_sag): nhìn trước hàng gần cổ phải phẳng hơn hàng ngực; xem bằng design kẻ sọc")
        if front:
            sw = shoulder_wing(P, cols, rows, mask, seam)
            if sw:
                out["shoulder_wing"] = sw
                if sw["share"] > SHOULDER_WING_FAIL:
                    issues.append(f"hàng vai cạnh cổ dốc ngược lên đỉnh vai {sw['px']:.0f} px quanh {sw['at'][1]} "
                                  "(shoulder_wing): sọc ôm cổ hình cánh chim; nhìn trước hàng vai nằm ngang hoặc dốc "
                                  "xuống theo vai")
        rev = row_even(P, cols, rows, mask)
        if rev:
            out["row_even"] = rev
            if rev["ratio"] > ROW_EVEN_FAIL:
                issues.append(f"các hàng thân cao không đều: nửa trên ~{rev['top_px']:.0f} px, nửa dưới "
                              f"~{rev['bottom_px']:.0f} px một hàng (gấp {rev['ratio']:.2f}; row_even): mốc nách lệch, "
                              "so với ảnh tham chiếu")
        cf = col_form(P, cols, rows, mask)
        if cf:
            out["col_form"] = cf
            if cf["ratio"] > COL_FORM_FAIL:
                issues.append(f"thân in phẳng: ô sát sườn rộng {cf['ratio']:.2f} lần ô giữa (col_form): thân là khối "
                              "trụ, cột phải hẹp dần về hai sườn - lưới đã lưu thì grid_reset về lưới máy; lưới máy mà vẫn phẳng thì báo not ok + agent_feedback, không spread/snap cho đều")
    if body and hood:
        hn = hood_neck(P, cols, rows, seam, box_wh)
        if hn:
            out["hood_neck"] = hn
            if hn["wide"] > HOOD_NECK_WIDE:
                issues.append(f"đường cổ bị kéo rộng tới mép mũ (gấp {hn['wide']:.2f} lần cổ template theo tỉ lệ "
                              f"thân, quanh {hn['at']}; hood_neck): cổ hoodie nằm trong mũ, mép mũ không phải đường "
                              "may cổ")
    if out["bunched"]:
        out["bunched_at"] = bunched_at(P, cols, rows, skip=dart_nodes(dart, cols, rows))
        where = ", ".join(f"c{b['c']} r{b['r']}" for b in out["bunched_at"][:8])
        issues.append(f"{out['bunched']} nút lưới dồn vào một chỗ (trùng px với nút bên cạnh): {where} (bunched_at)")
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
    if run and run["median_px"] > RUN_FAIL:
        issues.append(f"đoạn đường may lệch mép {run['median_px']:.0f} px liền quanh {run['worst_at']} (sides.run)")
    out["issues"] = issues
    out["ok"] = not issues
    return out


UNDER_FAR = 15  # px: a sleeve px this far from every traced stitch lies over the body (no seam joins them there)


def under_front(lab: np.ndarray, lines: np.ndarray, front_ids) -> np.ndarray:
    """(H, W) bool: px of pieces that can hang over a body (sleeves, cuffs: `front_ids`) farther than UNDER_FAR from
    every stitch the image model traced. A body's seam laid there is under that piece, out of sight - an armhole has
    its stitches along it, so a template armhole laid into the sleeve stays measured."""
    ids = [i for i in front_ids if i > 0]
    if not ids or lines is None or not lines.any():
        return np.zeros(lab.shape, bool)
    traced = cv2.dilate((lines > 0).astype(np.uint8), np.ones((2 * UNDER_FAR + 1,) * 2, np.uint8)) > 0
    return np.isin(lab, ids) & ~traced


RUN_SHARE = 0.04  # the stretch of seam a short seam (a neckline's bottom) takes: this share of the whole seam
RUN_MAX = 20  # px: a stretch with a point farther off is a seam under something in front, not measured
RUN_FAIL = 6  # px: a stretch this far off (median) fails the piece
RUN_PX = 80  # px of photo: the shortest stretch measured


def worst_run(d: np.ndarray, pts: np.ndarray | None, share: float = RUN_SHARE) -> dict | None:
    """The stretch of the seam (`share` of its points, in order along it) lying farthest off the edge, by its median:
    {median_px, p90_px, worst_at}. A short seam off by 10 px (the neckline over the collar's base, gen0015) hides in
    its 45° sector, which also holds the shoulders."""
    if pts is None or len(d) < 40:
        return None
    seg = np.hypot(*np.diff(np.asarray(pts, np.float64), axis=0).T)
    per_px = len(d) / max(1.0, float(seg[seg < 30].sum()))  # gaps (the frame, a pocket) left out
    # at least RUN_PX of seam: a corner (a sleeve's underarm tip) rounds off by a few px over a short stretch
    k = max(15, int(len(d) * share), int(RUN_PX * per_px))
    if len(d) <= k:
        return None
    win = np.lib.stride_tricks.sliding_window_view(np.asarray(d, np.float64), k)
    med = np.median(win, 1)
    # a seam running on under an arm / a hand over the piece meets the edge far and unevenly (gen0009's hands on the
    # hips: 17 px median, p90 37): out of sight, not off - only stretches lying all within RUN_MAX count
    med[win.max(1) > RUN_MAX] = -1
    if med.max() < 0:
        return None
    i = int(np.argmax(med))
    return {"median_px": round(float(med[i]), 1), "p90_px": round(float(np.percentile(win[i], 90)), 1),
            "shift": [0.0, 0.0], "worst_at": pts[i + k // 2].tolist()}


def _tri_index(P: np.ndarray, tris: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """(h, w) int: 1 + the grid triangle under each px of the box at (x0, y0), 0 off the grid."""
    idx = np.zeros((h, w), np.int32)
    for k, t in enumerate(tris):
        cv2.fillConvexPoly(idx, np.round((P[t] - (x0, y0)) * 4).astype(np.int32), k + 1, shift=2)
    return idx


def grid_view(photo: np.ndarray, mask: np.ndarray, points, cols: int, rows: int, seam: np.ndarray | None = None,
              design: np.ndarray | None = None, margin: int = 40, size: int = 1100, vis=1.0,
              box=None, dart: dict | None = None) -> tuple[bytes, dict]:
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
    st = printfile.lattice_open(printfile.grid_st(cols, rows), dart)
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
    line = (st_to_photo(P, cols, rows, printfile.lattice_open(_polyline(target_st(seam, vis), step=0.002), dart,
                                                               inverse=False)) - (x0, y0)) * k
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


def dome_warp(P: np.ndarray, cols: int, rows: int, block: tuple[int, int, int, int], amount: float) -> np.ndarray:
    """A ball under the block (the person: "hiệu ứng cầu"): amount > 0 swells it - the cells in the middle grow, those
    toward the rim shrink, as a sphere seen face on; < 0 pinches it. Each node inside the ellipse the block spans takes
    the lattice's place at radius r ** (1 - amount) (r = its distance from the block's middle, 1 on the ellipse), so
    the ellipse and everything outside it stay. Returns the displacement of every node ((n, 2)). The same as the
    step-3 editor's "Cầu"."""
    if not -0.9 <= amount <= 0.9:
        raise ValueError("dome amount: between -0.9 and 0.9")
    c0, c1, r0, r1 = block
    G = P.reshape(rows + 1, cols + 1, 2)
    D = np.zeros_like(G)
    hi, hj = (c1 - c0) / 2, (r1 - r0) / 2
    if hi < 1 or hj < 1 or not amount:
        return D.reshape(-1, 2)
    ic, jc = (c0 + c1) / 2, (r0 + r1) / 2
    for j in range(r0, r1 + 1):
        for i in range(c0, c1 + 1):
            u, v = (i - ic) / hi, (j - jc) / hj
            r = float(np.hypot(u, v))
            if r <= 1e-9 or r >= 1:
                continue
            k = r ** (1 - amount) / r
            x, y = ic + u * k * hi, jc + v * k * hj  # where on the lattice (fractional node) it takes its place
            i0, j0 = min(int(np.floor(x)), cols - 1), min(int(np.floor(y)), rows - 1)
            fx, fy = x - i0, y - j0
            q = (G[j0, i0] * (1 - fx) * (1 - fy) + G[j0, i0 + 1] * fx * (1 - fy) + G[j0 + 1, i0 + 1] * fx * fy
                 + G[j0 + 1, i0] * (1 - fx) * fy)
            D[j, i] = q - G[j, i]
    return D.reshape(-1, 2)


def bend_spread(P: np.ndarray, cols: int, rows: int, block: tuple[int, int, int, int], axis: str,
                bend: float = 0.0, spread: float = 0.0, straighten: float = 0.0) -> np.ndarray:
    """The block's runs (each row of it with axis "rows", each column with "cols") bowed and/or spread, symmetric about
    the run's middle, its two ends kept. bend: the middle pushed off the chord by this share of the chord's length
    (+ toward the higher row / column index: a row bows down, a column right; a parabola 4u(1-u)). spread: the cells
    at the middle grow by (1 + spread) and those at the ends shrink by (1 - spread) (-1 < spread < 1; the nodes slide
    along the run, u -> u - spread sin(2 pi u) / (2 pi)). straighten (0..1): each node's offset off the chord taken
    away by this share (1: the run a straight line, the nodes keeping their place along it). Returns the displacement of every node ((n, 2), 0 off the
    block). The same as the step-3 editor's "Cong / giãn"."""
    c0, c1, r0, r1 = block
    G = P.reshape(rows + 1, cols + 1, 2)
    D = np.zeros_like(G)
    if axis not in ("rows", "cols"):
        raise ValueError("axis: rows | cols")
    if not -0.95 < spread < 0.95:
        raise ValueError("spread: between -0.95 and 0.95")
    if not 0 <= straighten <= 1:
        raise ValueError("straighten: between 0 and 1")
    runs = [(G[j, c0:c1 + 1], (j, slice(c0, c1 + 1))) for j in range(r0, r1 + 1)] if axis == "rows" else \
        [(G[r0:r1 + 1, i], (slice(r0, r1 + 1), i)) for i in range(c0, c1 + 1)]
    for run, at in runs:
        n = len(run)
        if n < 3:
            continue
        u = np.linspace(0, 1, n)
        new = run.copy()
        if straighten:
            d = run[-1] - run[0]
            ln2 = float(d @ d)
            if ln2 > 1e-9:
                t = (run - run[0]) @ d / ln2
                new = run - straighten * (run - (run[0] + t[:, None] * d))
        if spread:
            s = np.clip(u - spread * np.sin(2 * np.pi * u) / (2 * np.pi), 0, 1) * (n - 1)
            k = np.minimum(np.floor(s).astype(int), n - 2)
            f = (s - k)[:, None]
            new = new[k] * (1 - f) + new[k + 1] * f
        if bend:
            d = run[-1] - run[0]
            ln = float(np.hypot(*d))
            if ln > 1e-9:
                nrm = np.array([-d[1], d[0]]) / ln  # a row going right: down; a column going down: left ...
                if axis == "cols":
                    nrm = -nrm  # ... so + bows a column toward the higher column index (right)
                new = new + (bend * ln * 4 * u * (1 - u))[:, None] * nrm
        D[at] = new - run
    return D.reshape(-1, 2)


def _block(op: dict, cols: int, rows: int) -> tuple[int, int, int, int]:
    cs = op.get("cols") or [0, cols]
    rs = op.get("rows") or [0, rows]
    c0, c1 = sorted(int(round(v)) for v in (cs[0], cs[-1]))
    r0, r1 = sorted(int(round(v)) for v in (rs[0], rs[-1]))
    return max(0, c0), min(cols, c1), max(0, r0), min(rows, r1)


def _snap_moves(P: np.ndarray, cols: int, rows: int, mask: np.ndarray, seam: np.ndarray | None,
                block: tuple[int, int, int, int], max_px: float, vis=1.0,
                dart: dict | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Where the seam (or a band's box) inside the block should move to land on the piece's edge: for points along
    it, the nearest edge px along the line's normal within max_px. (points st, displacement photo px, found)."""
    c0, c1, r0, r1 = block
    tgt = _polyline(target_st(seam, vis), step=0.004)
    tgt = tgt[_off_dart(tgt, dart)]  # a cap's dart sides: sewn into the centre seam, not to snap onto the edge
    tgt = printfile.lattice_open(tgt, dart, inverse=False)  # on the lattice (laid with the dart shut)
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


WARP_MIN_CELLS = 16  # a bend / spread / straighten / dome block spanning fewer cells: the lattice made finer first
LATTICE_MAX = 80     # cells each way (service.print_grid's limit)


def _catmull(A: np.ndarray, f: int, axis: int) -> np.ndarray:
    """A lattice's nodes along `axis` made f times as many, through a Catmull-Rom curve (the old nodes kept, the new
    ones on a smooth curve through them, not on the straight segments: the person, "đường dẫn không cong")."""
    A = np.moveaxis(A, axis, 0)
    n = A.shape[0] - 1
    ext = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]])  # ends carried on straight
    out = []
    for k in range(n):
        p0, p1, p2, p3 = ext[k], ext[k + 1], ext[k + 2], ext[k + 3]
        for m in range(f):
            t = m / f
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(A[-1])
    return np.moveaxis(np.stack(out), 0, axis)


def refine_lattice(P: np.ndarray, cols: int, rows: int, fc: int, fr: int) -> np.ndarray:
    """The grid with each cell split fc x fr (cols * fc, rows * fr), the new nodes on smooth curves through the old."""
    G = np.asarray(P, np.float64).reshape(rows + 1, cols + 1, 2)
    if fc > 1:
        G = _catmull(G, fc, 1)
    if fr > 1:
        G = _catmull(G, fr, 0)
    return G.reshape(-1, 2)


def grid_ops(points, cols: int, rows: int, ops: list[dict], mask: np.ndarray | None = None,
             seam: np.ndarray | None = None, vis=1.0, dart: dict | None = None,
             refine: bool = False) -> tuple[np.ndarray, list[dict]]:
    """Edit a grid. Each op works on a block of lattice nodes `cols` [c0, c1], `rows` [r0, r1] (inclusive node
    indices, as labelled in grid_view; default all) with a soft `falloff` (cells) round it:
      move   {dx, dy}                     shift the block (photo px)
      affine {scale?, rotate? (deg), dx?, dy?, center? [x, y]}  about the block's centre by default
      snap   {max_px? 30}                 move the block so the seam (a band: its box edge) inside it lands on the
                                          piece's edge (the nearest edge along the seam's normal), smoothly
      smooth {strength? 0.5, edges? false} pull each node toward its neighbours' mean (unkinks a dragged grid);
                                          edges: border nodes too, along the border (corners stay)
      set    {nodes: [[c, r, x, y], ...]} put single nodes exactly at photo px (no falloff)
      bend   {axis: rows|cols, amount}    bow each row (column) of the block, symmetric, ends kept: the middle off the
                                          chord by amount x its length (+ down / right; 0.05 = a gentle dome)
      spread {axis: rows|cols, amount}    slide the nodes along each row (column), symmetric, ends kept: the middle
                                          cells x (1 + amount), the end cells x (1 - amount) (-0.95..0.95)
      cover  {max_px? 8}                  nudge each node of the block (1-3 px steps, up to max_px) while that lowers
                                          (folds, piece px outside the lattice + half the lattice px off the piece):
                                          a band's tips / a corner the fit leaves bare (no falloff)
    refine: a bend / spread / straighten / dome on a block under WARP_MIN_CELLS cells across first splits every cell
    of the lattice (smoothly, up to LATTICE_MAX), so the warp has points enough to curve the lines - with few points
    the lines stayed straight between nodes that only moved apart (the person on the cap's crown). The op's report
    then has `lattice` [cols, rows]; the block indices of later ops are in the new numbering.
    Returns the new points and a report per op."""
    P = np.asarray(points, np.float64).copy().reshape(-1, 2)
    report = []
    common = {"op", "cols", "rows", "falloff"}
    known = {"move": {"dx", "dy"}, "affine": {"scale", "rotate", "dx", "dy", "center"}, "snap": {"max_px"},
             "smooth": {"strength", "edges"}, "set": {"nodes"}, "cover": {"max_px"},
             "bend": {"axis", "amount"}, "spread": {"axis", "amount"}, "straighten": {"axis", "amount"},
             "dome": {"amount"}}
    for op in ops or []:
        kind = str(op.get("op", ""))
        extra = set(op) - common - known.get(kind, set())
        if kind in known and extra:  # a misspelt key would be ignored silently
            raise ValueError(f"{kind}: unknown key(s) {sorted(extra)}; it takes {sorted(known[kind] | common)}")
        c0, c1, r0, r1 = _block(op, cols, rows)
        fall = float(op.get("falloff", 2 if kind != "smooth" else 0))
        grown = None
        if refine and kind in ("bend", "spread", "straighten", "dome"):
            fc = int(np.clip(np.ceil(WARP_MIN_CELLS / max(c1 - c0, 1)), 1, max(1, LATTICE_MAX // cols)))
            fr = int(np.clip(np.ceil(WARP_MIN_CELLS / max(r1 - r0, 1)), 1, max(1, LATTICE_MAX // rows)))
            if fc > 1 or fr > 1:
                P = refine_lattice(P, cols, rows, fc, fr)
                cols, rows = cols * fc, rows * fr
                c0, c1, r0, r1 = c0 * fc, c1 * fc, r0 * fr, r1 * fr
                fall *= max(fc, fr)
                grown = [cols, rows]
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
            sts, mv, found = _snap_moves(P, cols, rows, mask, seam, (c0, c1, r0, r1), float(op.get("max_px", 30)), vis,
                                         dart)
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
        elif kind == "cover":
            if mask is None:
                raise ValueError("cover needs the piece's mask")
            core = np.flatnonzero(_block_weights(cols, rows, c0, c1, r0, r1, 0).reshape(-1) > 0)
            P, rep = _cover(P, cols, rows, mask, core, float(op.get("max_px", 8)))
            report.append({"op": kind, **rep})
        elif kind in ("bend", "spread", "straighten", "dome"):
            amt = float(op.get("amount", 0 if kind != "straighten" else 1))
            if kind == "dome":
                D = dome_warp(P, cols, rows, (c0, c1, r0, r1), amt)
            else:
                D = bend_spread(P, cols, rows, (c0, c1, r0, r1), str(op.get("axis", "rows")),
                                bend=amt if kind == "bend" else 0.0, spread=amt if kind == "spread" else 0.0,
                                straighten=amt if kind == "straighten" else 0.0)
            # the nodes round the block follow the nearest block node's shift, fading over `falloff`
            G = D.reshape(rows + 1, cols + 1, 2)
            jj = np.clip(np.arange(rows + 1), r0, r1)[:, None]
            ii = np.clip(np.arange(cols + 1), c0, c1)[None, :]
            P = P + wgt * G[jj, ii].reshape(-1, 2)
            report.append({"op": kind, **({} if kind == "dome" else {"axis": op.get("axis", "rows")}), "max_shift_px":
                           round(float(np.hypot(*D.T).max()), 1), **({"lattice": grown} if grown else {})})
        else:
            raise ValueError(f"op: move | affine | snap | smooth | set | cover | bend | spread | straighten | dome "
                             f"(got {kind!r})")
    return P, report



# --- scores 0..100 per build step, with what still fails (the app shows them; the agent reads the same numbers) ------
PASS = 95  # a step or piece at or over this passes (the user: > 90 everywhere; 2026-12-08: "tăng chỉ số đánh giá lên, thật khắt khe")


def _cover(P: np.ndarray, cols: int, rows: int, mask: np.ndarray, nodes, max_px: float = 8.0):
    """Greedy: move single nodes (8 directions, 3 then 1.5 px, each at most max_px from where it started) while
    (folds on the piece, uncovered px + spill px / 2) drops. Measured in a box round the moved nodes only."""
    h, w = mask.shape
    tris = printfile.grid_tris(cols, rows)
    start = P.copy()
    pad = 12
    x0, y0 = np.floor(P[nodes].min(0) - pad - max_px).astype(int)
    x1, y1 = np.ceil(P[nodes].max(0) + pad + max_px).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    sub = mask[y0:y1, x0:x1]
    near = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    # only the triangles touching the moved nodes change: the rest is measured once
    touch = np.isin(tris, nodes).any(1)
    T = tris[touch]

    def cost(Q):
        a, b, c = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        tc = np.clip(np.round((a + b + c) / 3).astype(int), 0, (w - 1, h - 1))
        folds = int((((area * sign) <= 1e-6) & near[tc[:, 1], tc[:, 0]]).sum())
        hull = _tri_index(Q, tris, x0, y0, x1 - x0, y1 - y0) > 0
        return (folds, float((sub & ~hull).sum() + 0.5 * (hull & ~sub).sum()))

    A = P[tris[:, 1]] - P[tris[:, 0]]
    B = P[tris[:, 2]] - P[tris[:, 0]]
    sign = np.sign(np.median(A[:, 0] * B[:, 1] - B[:, 0] * A[:, 1])) or 1.0
    cur = before = cost(P)
    dirs = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for _ in range(8):
        better = False
        for n in nodes:
            for st in (3.0, 1.5):
                for dx, dy in dirs:
                    Q = P.copy()
                    Q[n] += (dx * st, dy * st)
                    if np.hypot(*(Q[n] - start[n])) > max_px:
                        continue
                    c = cost(Q)
                    if c < cur:
                        P, cur, better = Q, c, True
        if not better:
            break
    moved = int((np.abs(P - start).max(1) > 1e-6).sum())
    return P, {"nodes": moved, "folds": [before[0], cur[0]], "bare_px": [round(before[1]), round(cur[1])]}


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


SPLIT_HARD = ("seam_inside", "seam_far")  # kinds that fail their piece at any count (a missing border; a border
# 15-40 px beside its stitches over 60+ px, seamlines.far_lines)
SPLIT_HARD_CAP = 80
SPLIT_KINDS = {"bleed": "màu mảnh tràn sang mảnh khác", "jagged": "viền răng cưa", "ragged": "đường giáp mảnh nham nhở", "cloth_out": "vải sát mép chưa có mảnh", "wall_in": "tường / da sát mép bị tính là mảnh", "off_seam": "đường giáp lệch đường chỉ", "patch_off": "túi tô to hơn đường chỉ túi", "seam_inside": "đường chỉ chạy trong một mảnh: thiếu đường giáp (đầu tay áo / mặt dưới tay / dải thân sau tô nhầm)", "seam_far": "đường giáp chạy song song cách đường chỉ 15-40 px (labels_refine seam band ~40 / seam_graph_edit)","nick": "khía / gai 1-2 px ở viền",
               "wavy": "đường giáp gợn sóng", "island": "mảnh lẻ tách rời",
               "uneven": "bo (cổ / tay / gấu) rộng không đều", "off_edge": "viền mảnh lệch mép thật",
               "fringe": "viền sót", "skin_in": "lấn vào da",
               "warm_in": "vật che ấm (đầu ngón tay, móng, tóc, tường ấm) bị tính là mảnh",
               "uncovered": "chỗ áo chưa có mảnh"}


def score_split(c: dict, garment_px: int) -> dict:
    """Step 2 from split_check: flagged px against 1% of the garment (all flagged = 0), and each piece on its own:
    its flagged px against 1% of its area or SPLIT_PIECE_EDGE of its border px (at least SPLIT_PIECE_MIN) - a cuff
    wrong all round hid in the whole garment's budget. The step passes only when the whole map and every piece pass."""
    flagged = c.get("flagged_px", 0)
    sc = 100 * (1 - flagged / max(1.0, 0.01 * garment_px))
    pieces = {}
    for p, v in (c.get("pieces") or {}).items():
        n = v.get("px") or 0
        if not n:
            continue
        budget = max(SPLIT_PIECE_MIN, 0.01 * n, SPLIT_PIECE_EDGE * (v.get("border") or 0))
        ps = _clamp(100 * (1 - (v.get("flagged") or 0) / budget))
        if any((v.get("by_kind") or {}).get(k) for k in SPLIT_HARD):
            # a missing border is a wrong map however few px the stitch covers (round 34: a 97 px cap seam inside F,
            # F 99 in a 2.1k px budget, the fit's left side 41 px off)
            ps = min(ps, SPLIT_HARD_CAP)
        worst = sorted((v.get("by_kind") or {}).items(), key=lambda kv: -kv[1])[:3]
        pieces[p] = {"score": ps, "ok": bool(ps >= PASS), "flagged_px": v.get("flagged") or 0,
                     "worst": {k: n_ for k, n_ in worst}}
    issues = [f"{SPLIT_KINDS.get(k, k)}: {n} px" for k, n in sorted((c.get("by_kind") or {}).items(), key=lambda kv: -kv[1]) if n]
    bad = [p for p, v in pieces.items() if not v["ok"]]
    if bad:
        issues.insert(0, "mảnh chưa đạt: " + ", ".join(
            f"{p} {pieces[p]['score']:.0f} ({pieces[p]['flagged_px']} px: "
            + ", ".join(f"{SPLIT_KINDS.get(k, k)} {n}" for k, n in pieces[p]['worst'].items()) + ")" for p in bad))
    issues += [f"vùng {t['box']} (điểm lỗi {t['score']:.0f})" for t in (c.get("top") or [])[:5]]
    return {"score": _clamp(sc), "ok": bool(sc >= PASS and not bad), "issues": issues, "pieces": pieces}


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
    # the whole piece mirrored: the flips below are against the piece's own usual turn, so a print turned over
    # everywhere (a sleeve's sides swapped) shows no flip px - photo and canvas are both y-down and the camera sees
    # the cloth's outside, so the map keeps its turn (det > 0)
    out["mirrored"] = md < 0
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
            "squeezed_px": int(d["squeezed"].sum()), "stretched_px": int(d["stretched"].sum()),
            "warp_spot_px": warp_spot(d["squeezed"] | d["stretched"]), "mirrored": bool(d.get("mirrored", False))}


WARP_SPOT_PX = 1200  # one squeezed / stretched spot this large (and WARP_SPOT_SHARE of the piece) fails the piece
WARP_SPOT_SHARE = 0.002


def warp_spot(mask: np.ndarray, gap: int = 9) -> int:
    """px of the largest squeezed / stretched spot (px grouped as defect_clusters does). Spread thin over a big piece,
    4x warp hides under the 2% bar; packed in one place it shows: the print crushed flat in the corner under a hand
    (gen0024 F, 2.7k px = 0.6%) or a row smeared under a hoodie's hood (gen0018 B, 15.9k px = 3%), both scored 96-98.
    On 14 other samples the largest spot that looked right was 731 px."""
    if not mask.any():
        return 0
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((gap, gap), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    best = 0
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        best = max(best, int((mask[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)).sum()))
    return best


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


FIT_FLIP_MAX = 0.0005  # share of a piece's print px flipped / torn it may have (was 0.001)
FIT_COVER_MIN = 0.99  # the least share of a piece's px with print (was 0.985)
FLIP_NOTE_PX = 20  # flipped print px below this are not listed as an issue (they still cost score)


RIGID_TOL_PIECES = ("crown", "brim", "brimunder")  # a cap's stiff pieces: the seam off the edge judged by share
RIGID_TOL = 0.012  # of the piece's width, on top of the px bars below: the person's own brim on cap10table (2026-12-09)
# sat 4-6 px inside a ~930 px brim's soft rolled rim and 11 px over the crown at one corner - invisible, it looked
# better than the machine's - and scored 75 ("tôi kéo đẹp hơn mà điểm chấm lại thấp"); the px bars were set on
# garments' seams, where 6 px off shows


SEAM_OUT_TOL = 6.0  # px the seam may lie outside the piece's edge (seam allowance) and count as on it


def score_grid(c: dict) -> dict:
    """Step 3, one piece, from grid_check: coverage, seam on the edge, and how the print comes out on the piece's
    pixels (flips, tears: what shows); the lattice's own folds count a little (off the print they do not show)."""
    tol = float(c.get("seam_tol") or 0)
    med = max(0.0, ((c.get("seam_to_edge_px") or {}).get("median") or 0) - tol)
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
    sc -= 0.5 * max(0.0, ((c.get("seam_to_edge_px") or {}).get("p90") or 0) - 10 - tol)
    # one side far off (the neckline 60 px low) hides in the median of the whole seam: the worst side counts too
    side, worst = max(((k, v.get("median_px", 0)) for k, v in (c.get("sides") or {}).items()),
                      key=lambda kv: kv[1], default=(None, 0))
    worst = max(0.0, worst - tol)
    sc -= min(40.0, 2.5 * max(0.0, worst - 4))
    if not measured:
        sc -= min(15, 1.5 * c.get("folds", 0)) + 8 * max(0.0, c.get("stretch", 1) - 4)
    # nodes bunched into one point: the lattice is broken even where the print is right (it shows in the editor and a
    # saved grid keeps it) - always counts
    sc -= min(40.0, 2.0 * c.get("bunched", 0))
    mirrored = bool(pr.get("mirrored"))
    if mirrored:  # the whole print turned over (numbers read backwards): no flip px show it, the piece is wrong
        sc -= 60
    issues =[i for i in (c.get("issues") or []) if not (measured and ("tam giác lưới bị gập" in i or "ô lưới không đều" in i))]
    if worst > 4 and side != "run":  # the run has its own line (grid_check)
        issues.append(f"cạnh {side}: đường may lệch mép {worst:.0f} px")
    if warp > 0.02:
        issues.append(f"bản in bị bóp / giãn quá 4 lần ở {warp:.0%} mảnh (bóp {pr.get('squeezed_px', 0)} px, "
                      f"giãn {pr.get('stretched_px', 0)} px)")
    # a few stray px (a seam's corner, a fold's tip) still count in the score and the 0.1% bar, but listing them as an
    # issue sent agents hunting for a flip they could not find (6-9 px on F/R of a dozen samples): only a real spot
    if (pr.get("flip_px") or 0) >= FLIP_NOTE_PX or (pr.get("flip_px") and bad >= 0.001):
        issues.append(f"bản in bị lật ở {pr['flip_px']} px của mảnh (cục bộ; xem print_review)")
    if pr.get("tear_px"):
        issues.append(f"bản in bị kéo rách / nhoè ở {pr['tear_px']} px")
    if mirrored:
        issues.append("cả mảnh in ngược (soi gương: số đọc ngược), hai cạnh của mảnh bị ghép đảo")
    spot = pr.get("warp_spot_px") or 0
    spot_off = spot >= WARP_SPOT_PX and spot / n >= WARP_SPOT_SHARE
    if spot_off:
        sc -= min(30.0, 10 + spot / 500)
        issues.append(f"một cụm bản in bị bóp / giãn quá 4 lần {spot} px liền ({spot / n:.1%} mảnh; warp_spot): "
                      f"xem print_review, ô vuông bị ép dẹt ở một chỗ")
    run = ((c.get("sides") or {}).get("run") or {})
    run_off = (run.get("median_px") or 0) > RUN_FAIL + tol
    npl = c.get("neck_pull") or {}
    neck_off = (npl.get("share") or 0) > NECK_PULL_FAIL
    if neck_off:
        sc -= min(30.0, 600 * (npl["share"] - NECK_PULL_FAIL) + 10)
    sag_off = bool(npl.get("front")) and (npl.get("sag_share") or 0) < -NECK_SAG_FAIL
    if sag_off:
        sc -= min(30.0, 600 * (-npl["sag_share"] - NECK_SAG_FAIL) + 10)
    sw = c.get("shoulder_wing") or {}
    wing_off = (sw.get("share") or 0) > SHOULDER_WING_FAIL
    if wing_off:
        sc -= min(30.0, 300 * (sw["share"] - SHOULDER_WING_FAIL) + 10)
        if not any("shoulder_wing" in i for i in issues):
            issues.append(f"hàng vai dốc ngược lên đỉnh vai ({sw['share']:.3f}; shoulder_wing)")
    rev = c.get("row_even") or {}
    rows_off = (rev.get("ratio") or 0) > ROW_EVEN_FAIL
    if rows_off:
        sc -= min(30.0, 50 * (rev["ratio"] - ROW_EVEN_FAIL) + 10)
        if not any("row_even" in i for i in issues):
            issues.append(f"các hàng thân cao không đều (gấp {rev['ratio']:.2f}; row_even)")
    cf = c.get("col_form") or {}
    flat_off = (cf.get("ratio") or 0) > COL_FORM_FAIL
    if flat_off:
        sc -= min(30.0, 100 * (cf["ratio"] - COL_FORM_FAIL) + 10)
        if not any("col_form" in i for i in issues):
            issues.append(f"thân in phẳng, cột sườn rộng {cf['ratio']:.2f} lần cột giữa (col_form)")
    hn = c.get("hood_neck") or {}
    hood_off = (hn.get("wide") or 0) > HOOD_NECK_WIDE
    if hood_off:
        sc -= min(30.0, 60 * (hn["wide"] - HOOD_NECK_WIDE) + 10)
        if not any("hood_neck" in i for i in issues):
            issues.append(f"đường cổ bị kéo rộng tới mép mũ (gấp {hn['wide']:.2f} lần; hood_neck)")
    if tol:  # within a stiff piece's share: grid_check's px-bar lines no longer stand
        issues = [i for i in issues if not ((med <= 3 and "lệch mép mảnh" in i) or (not run_off and "sides.run" in i))]
    if run_off and not any("sides.run" in i for i in issues):  # a short seam (the neckline's bottom) off as a whole
        issues.append(f"đoạn đường may lệch mép {run['median_px']:.0f} px liền quanh {run.get('worst_at')} (sides.run)")
    return {"score": _clamp(sc), "ok": bool(sc >= PASS and bad < FIT_FLIP_MAX and c.get("coverage", 1) >= FIT_COVER_MIN
                                            and not c.get("bunched") and not mirrored and not run_off
                                            and not neck_off and not sag_off and not wing_off and not hood_off and not spot_off and not rows_off
                                            and not flat_off),
            "issues": issues}


MISSING_MIN_PX = 100  # px of a panel on the map: fewer is a stray speck, not a piece the template should have


def missing_pieces(lab: np.ndarray, built: list[str]) -> list[str]:
    """Panels painted on the map (labels.png, >= MISSING_MIN_PX px) with no piece in the built template (cuff counts
    as built when cuffL / cuffR is)."""
    from fullprint.layers import NAMES
    counts = np.bincount(np.asarray(lab).ravel(), minlength=len(NAMES) + 1)
    out = []
    for i, name in enumerate(NAMES):
        if counts[i + 1] >= MISSING_MIN_PX and not any(b == name or b.startswith(name) for b in built):
            out.append(name)
    return out
