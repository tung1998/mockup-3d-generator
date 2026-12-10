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
SEAM_SHARE = 0.4  # a traced line is a seam between pieces when this share of it runs near a piece / piece border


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


def draw(client, photo: np.ndarray, lab: np.ndarray, prompt: str = PROMPT) -> tuple[np.ndarray, dict]:
    """One model call on the garment's box (padded): (uint8 mask in the photo's frame, info)."""
    h, w = lab.shape
    ys, xs = np.nonzero(lab > 0)
    if not len(ys):
        raise ValueError("no garment in the panel map")
    x0, y0 = max(0, int(xs.min()) - PAD), max(0, int(ys.min()) - PAD)
    x1, y1 = min(w, int(xs.max()) + PAD + 1), min(h, int(ys.max()) + PAD + 1)
    crop = photo[y0:y1, x0:x1]
    out = np.asarray(client.edit_image(Image.fromarray(crop), prompt).convert("RGB"))
    m, moved = align_back(out, crop)
    full = np.zeros((h, w), np.uint8)
    full[y0:y1, x0:x1] = m.astype(np.uint8) * 255
    return full, {"box": [x0, y0, x1, y1], "moved_px": round(moved, 2), "line_px": int(m.sum()),
                  "model_size": list(out.shape[1::-1])}


PATCH_PIECES = ("pocket",)  # sewn on top of another piece: its edge is a fold, topstitched a few px inside
PATCH_INSET = 2  # px inside a patch piece's border: a traced line there is its topstitching, not the seam


def guide(lines: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """float32 map, highest on the middle of each seam line, 0 away from lines and on the garment's outline."""
    from fullprint.layers import NAMES
    m = (lines > 0).astype(np.uint8)
    g = (lab > 0).astype(np.uint8)
    m[cv2.distanceTransform(g, cv2.DIST_L2, 3) <= 4] = 0  # the outline is not a seam between pieces
    # a patch pocket's border is its folded edge; the stitches the model traces run inside it (a kangaroo pocket's
    # openings are not sewn at all): never pull the border onto them nor judge it against them
    for name in PATCH_PIECES:
        if name in NAMES:
            patch = (lab == NAMES.index(name) + 1).astype(np.uint8)
            if patch.any():
                m[cv2.distanceTransform(patch, cv2.DIST_L2, 3) > PATCH_INSET] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TWIN_GAP, TWIN_GAP))
    band = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    dt = cv2.distanceTransform(band, cv2.DIST_L2, 3)
    # normalise per band: the middle of a thin line and of a twin band both peak at ~1
    peak = cv2.dilate(dt, np.ones((TWIN_GAP, TWIN_GAP), np.uint8))
    return cv2.GaussianBlur((dt / np.maximum(peak, 1e-3)).astype(np.float32) * (band > 0), (0, 0), 1.0)


SEAT_R = 8  # px across a traced line searched for the photo's stitch groove
SEAT_U = 7  # px along the line averaged: rib / knit texture across the seam cancels, the groove along it stays
SEAT_DEPTH = 15.0  # L (0-255) a groove is darker than the cloth 2-3 px either side of it: a stitch line, not shade
SEAT_SIGMA = 10.0  # px: the shift is smoothed along the line (one groove, not a jump per px)


def seat(lines: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """The traced lines moved onto the photo's own stitch groove where there is a clear one nearby: Codex redraws
    the photo and its lines sit 3-9 px off the real groove on some rib bands (gen0021 hem: groove y 1281, trace
    y 1284-1290). Per point of a line's middle: the lightness profile across it (averaged along it), the nearest
    narrow groove (darker than both sides 2-3 px away by SEAT_DEPTH) within SEAT_R; a point already on a groove
    stays; the shifts are smoothed along the line and every traced px moves with its nearest middle point. Where
    no clear groove is found the line stays where Codex drew it."""
    m = (lines > 0).astype(np.uint8)
    h, w = m.shape
    if not m.any() or photo.shape[:2] != (h, w):
        return lines
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TWIN_GAP, TWIN_GAP))
    band = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    dt = cv2.distanceTransform(band, cv2.DIST_L2, 3)
    mid = (dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8)) - 0.01)
    b = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 3)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
    jxx, jxy, jyy = (cv2.GaussianBlur(v, (0, 0), 4) for v in (gx * gx, gx * gy, gy * gy))
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # the line's normal
    ys, xs = np.nonzero(mid)
    nx, ny = np.cos(ang[ys, xs]), np.sin(ang[ys, xs])
    L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    R, U = SEAT_R, SEAT_U
    t = np.arange(-R, R + 1, dtype=np.float32)
    u = np.arange(-U, U + 1, dtype=np.float32)
    n = len(xs)
    X = xs[:, None, None] + t[None, :, None] * nx[:, None, None] - u[None, None, :] * ny[:, None, None]
    Y = ys[:, None, None] + t[None, :, None] * ny[:, None, None] + u[None, None, :] * nx[:, None, None]
    prof = cv2.remap(L, X.reshape(n, -1).astype(np.float32), Y.reshape(n, -1).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT).reshape(n, 2 * R + 1, 2 * U + 1).mean(2)
    n2 = 2 * R + 1
    pad = np.pad(prof, ((0, 0), (3, 3)), mode="edge")
    dep = np.minimum(np.minimum(pad[:, 0:n2], pad[:, 1:1 + n2]), np.minimum(pad[:, 5:5 + n2], pad[:, 6:6 + n2])) - prof
    locmin = (prof <= np.roll(prof, 1, 1)) & (prof <= np.roll(prof, -1, 1))
    good = (dep >= SEAT_DEPTH) & locmin
    good[:, 0] = good[:, -1] = False
    dist = np.where(good, np.abs(t)[None], 99)
    ti = np.argmin(dist, 1)
    found = dist[np.arange(n), ti] < 99
    on = good[:, R - 1:R + 2].any(1)
    sh = np.where(on, 0.0, t[ti])
    ok = found | on
    # smoothed as a vector (dx, dy): the normal's sign flips from point to point, a scalar shift would cancel out
    W = np.zeros((h, w), np.float32)
    DX = np.zeros((h, w), np.float32)
    DY = np.zeros((h, w), np.float32)
    W[ys[ok], xs[ok]] = 1
    DX[ys[ok], xs[ok]] = (sh * nx)[ok]
    DY[ys[ok], xs[ok]] = (sh * ny)[ok]
    Wb = cv2.GaussianBlur(W, (0, 0), SEAT_SIGMA)
    share = Wb / np.maximum(cv2.GaussianBlur(mid.astype(np.float32), (0, 0), SEAT_SIGMA), 1e-6)
    keep = share > 0.4
    mx = np.where(keep, cv2.GaussianBlur(DX, (0, 0), SEAT_SIGMA) / np.maximum(Wb, 1e-6), 0.0)
    my = np.where(keep, cv2.GaussianBlur(DY, (0, 0), SEAT_SIGMA) / np.maximum(Wb, 1e-6), 0.0)
    _, lbl = cv2.distanceTransformWithLabels((~mid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    idx = np.zeros(int(lbl.max()) + 1, np.int64)
    idx[lbl[ys, xs]] = ys * w + xs
    qy, qx = np.nonzero(m)
    near = idx[lbl[qy, qx]]
    out = np.zeros((h, w), np.uint8)
    out[np.clip(np.round(qy + my.ravel()[near]).astype(int), 0, h - 1),
        np.clip(np.round(qx + mx.ravel()[near]).astype(int), 0, w - 1)] = 255
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _piece_borders(lab: np.ndarray) -> np.ndarray:
    """px on a piece / piece border (both sides garment)."""
    g = lab > 0
    e = np.zeros(lab.shape, bool)
    e[:, 1:] |= (lab[:, 1:] != lab[:, :-1]) & g[:, 1:] & g[:, :-1]
    e[1:] |= (lab[1:] != lab[:-1]) & g[1:] & g[:-1]
    return e


def judged_lines(lab: np.ndarray, lines: np.ndarray, reach: float = 15.0, e: np.ndarray | None = None) -> np.ndarray:
    """The middle of the traced seam lines `off_lines` judges the piece borders against (bool, photo size): the
    guide's ridge, only lines most of whose length runs within `reach` px of a piece / piece border (a hem's
    stitching inside one piece is no seam between two). aop_view seams=true draws exactly these."""
    gd = guide(lines, lab)
    mid = (gd > 0.05) & (gd >= 0.5 * cv2.dilate(gd, np.ones((TWIN_GAP, TWIN_GAP), np.uint8)))
    if not mid.any():
        return mid
    e = _piece_borders(lab) if e is None else e
    near_e = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3) <= reach
    n, cc = cv2.connectedComponents(mid.astype(np.uint8), connectivity=8)
    tot = np.bincount(cc[mid], minlength=n)
    close = np.bincount(cc[mid & near_e], minlength=n)
    keep = close >= SEAM_SHARE * np.maximum(tot, 1)
    keep[0] = False
    return keep[cc] & mid


def off_lines(lab: np.ndarray, lines: np.ndarray, tol: float = 3.0, reach: float = 15.0,
              photo: np.ndarray | None = None) -> np.ndarray:
    """Piece / piece border px more than `tol` px from the middle of a seam line that runs within `reach` px:
    a seam drawn off its stitches. With `photo` (the white garment) a border px counts only when it is off the
    traced line AND off that line seated on the photo's groove (`seat`): a border on the real groove is right even
    where Codex drew its line a few px beside it (agents' most voted check complaint, 2026-12-07); a border off
    both stays flagged (gen0021's hem 11 px inside the rib still is)."""
    if photo is not None:
        off = off_lines(lab, lines, tol, reach)
        if off.any():
            seated = seat(lines, photo)
            if (seated != lines).any():
                off &= off_lines(lab, seated, tol, reach)
        return off
    g = lab > 0
    e = _piece_borders(lab)
    mid = judged_lines(lab, lines, reach, e)
    if not mid.any():
        return np.zeros(lab.shape, bool)
    dist = cv2.distanceTransform((~mid).astype(np.uint8), cv2.DIST_L2, 3)
    # near the outline the traced line is dropped (guide) and the seam fades into the corner: not judged there
    inner = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3) > 8
    off = e & inner & (dist > tol) & (dist <= reach) & ~rim_borders(lab)
    return off & ~_past_tips(off, mid, reach, e)


RIM_PAIRS = (("brim", "brimunder"),)  # two faces of one piece meeting at its rim: an edge, no seam to stitches


def rim_borders(lab: np.ndarray) -> np.ndarray:
    """Border px between two faces of one part (a cap brim's top and underside): the brim's rim, a physical edge
    with rows of topstitching beside it, never a seam off its stitches (cap08trucker brimunder 93 on off_seam
    against the underside's stitch rows, 2026-12-09)."""
    from fullprint.layers import NAMES
    out = np.zeros(lab.shape, bool)
    k = np.ones((3, 3), np.uint8)
    for a, b in RIM_PAIRS:
        if a in NAMES and b in NAMES:
            ma, mb = lab == NAMES.index(a) + 1, lab == NAMES.index(b) + 1
            if ma.any() and mb.any():
                out |= (cv2.dilate(ma.astype(np.uint8), k) > 0) & (cv2.dilate(mb.astype(np.uint8), k) > 0)
    return out


FAR = 40  # px: a traced stitch this far from a bare piece / piece border can still be that border's seam
FAR_LEN = 60  # px of border: a shorter bare stretch is a corner / a gap in the trace
FAR_SHARE = 0.8  # share of the stretch that has a traced line within reach..FAR (one parallel line, not one spot)
FAR_RUN = 0.6  # the stretch's nearest line points span at least this share of the stretch's length
FAR_STEADY = 15.0  # px: the offset's 10-90 percentile spread; more is a line crossing / ending near, not beside it


FAR_EDGE_PIECES = ("brim", "brimunder")  # a cap's brim meets the crown at its own edge, not a seam beside stitches:
# the rows of topstitching on the brim (and the crown's above it) run 15-40 px beside that border (cap02-04, brim 78-80)


def far_lines(lab: np.ndarray, lines: np.ndarray, reach: float = 15.0) -> np.ndarray:
    """Piece / piece border px with NO traced stitch within `reach` px but one within FAR px, along a stretch of at
    least FAR_LEN px: the seam drawn 15-40 px beside its stitches (round 35, gen0035: the F/L armhole 20-30 px off its
    twin stitching for 180 px, split 99; off_lines only judges a border within `reach` of a line, so it never saw
    it - agent_feedback 41591d5cb3)."""
    out = np.zeros(lab.shape, bool)
    gd = guide(lines, lab)
    mid = (gd > 0.05) & (gd >= 0.5 * cv2.dilate(gd, np.ones((TWIN_GAP, TWIN_GAP), np.uint8)))
    if not mid.any():
        return out
    g = lab > 0
    e = _piece_borders(lab) & (cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3) > 8)
    from fullprint.layers import NAMES
    edge = np.isin(lab, [NAMES.index(n) + 1 for n in FAR_EDGE_PIECES if n in NAMES])
    e &= ~cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    dist = cv2.distanceTransform((~mid).astype(np.uint8), cv2.DIST_L2, 3)
    bare = e & (dist > reach)
    if not bare.any():
        return out
    _, idx = cv2.distanceTransformWithLabels((~mid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    my, mx = np.nonzero(mid)
    qx = np.zeros(int(idx.max()) + 1)
    qy = np.zeros_like(qx)
    qx[idx[my, mx]], qy[idx[my, mx]] = mx, my
    n, cc = cv2.connectedComponents(cv2.dilate(bare.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)
    for i in range(1, n):
        comp = (cc == i) & bare
        k = int(comp.sum())
        if k < FAR_LEN:
            continue
        near = comp & (dist <= FAR)
        if near.sum() < FAR_SHARE * k:
            continue
        # one line running beside the border: its nearest points run the same way at a steady offset (an occlusion
        # edge with an unrelated seam ending near it - a cuff, a hem - is not that, gen0022)
        ys, xs = np.nonzero(near)
        d = dist[near]
        lx, ly = qx[idx[near]], qy[idx[near]]
        db, dl = _direction(ys, xs), _direction(ly, lx)
        if db is None or dl is None or abs(float(db @ dl)) < np.cos(np.radians(ALONG_DEG)):
            continue
        ext_b = float(np.ptp(np.c_[xs, ys] @ db))
        ext_l = float(np.ptp(np.c_[lx, ly] @ dl))
        if ext_l < FAR_RUN * ext_b or float(np.subtract(*np.percentile(d, [90, 10]))) > FAR_STEADY:
            continue
        out |= near
    return out


TIP_SIDE = 5  # px along the line on each side of the nearest point: the line runs past a border px, not ends there
ALONG_DEG = 35  # a line judges a border only when it runs within this angle of the border's direction there
DIR_R = 6  # px around a point to read the border's / the line's direction


def _direction(ys: np.ndarray, xs: np.ndarray) -> np.ndarray | None:
    """The main direction (unit, x y) of a cloud of px, None for fewer than 4."""
    if len(xs) < 4:
        return None
    c = np.c_[xs, ys].astype(np.float64)
    c -= c.mean(0)
    w, v = np.linalg.eigh(c.T @ c)
    return v[:, -1]


def _past_tips(off: np.ndarray, mid: np.ndarray, reach: float, e: np.ndarray | None = None) -> np.ndarray:
    """Flagged border px that lie beyond the END of a traced line (where three pieces meet, the line stops at a
    band that is sewn on top, a gap in the trace): no stitch runs along them, so there is nothing to judge them by.
    A border px is judged only when the traced line passes it, i.e. near its nearest line point the line runs on to
    both sides across the direction to it (at least TIP_SIDE px each way, not mostly behind)."""
    out = np.zeros(off.shape, bool)
    if not off.any():
        return out
    _, near = cv2.distanceTransformWithLabels((~mid).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    my, mx = np.nonzero(mid)
    qx = np.zeros(int(near.max()) + 1)
    qy = np.zeros_like(qx)
    qx[near[my, mx]], qy[near[my, mx]] = mx, my
    r = int(reach)
    for y, x in zip(*np.nonzero(off)):
        k = near[y, x]
        px, py = qx[k], qy[k]
        dx, dy = x - px, y - py
        n = max(float(np.hypot(dx, dy)), 1e-6)
        ux, uy = dx / n, dy / n
        sel = (np.abs(mx - px) <= r) & (np.abs(my - py) <= r)
        ax, ay = mx[sel] - px, my[sel] - py
        along_u = ax * ux + ay * uy
        across = -ax * uy + ay * ux
        side = (np.abs(across) >= TIP_SIDE) & (along_u >= -np.abs(across))
        if not ((side & (across > 0)).any() and (side & (across < 0)).any()):
            out[y, x] = True
            continue
        if e is None:
            continue
        # the line must run along the border, not across it (a seam traced on past a band sewn across it, gen0014;
        # a line turning a corner at a three-piece point, gen0017)
        by, bx = np.nonzero(e[max(0, y - DIR_R):y + DIR_R + 1, max(0, x - DIR_R):x + DIR_R + 1])
        ln = (np.abs(mx - px) <= DIR_R) & (np.abs(my - py) <= DIR_R)
        db, dl = _direction(by, bx), _direction(my[ln], mx[ln])
        if db is not None and dl is not None and abs(float(db @ dl)) < np.cos(np.radians(ALONG_DEG)):
            out[y, x] = True
    return out


BAND_REACH = 30  # px: a rib band is at most this wide from the garment's outline to its traced seam
BAND_SHARE = 0.15  # a strip cut off by the line is at most this share of the piece it is sewn to
NECK_DEPTH = 10  # px inside the garment's convex hull: the neck opening, not a shallow dip of the outline


def extend_bands(lab: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """A rib band the panel map shows only in part (a sliver of the collar) grown over the whole strip the traced
    seam cuts off the piece it is sewn to: the part of that piece the line separates from its bulk, touching the
    band, never farther than BAND_REACH px from the outline. A gap in the trace leaves the strip joined to the bulk,
    so nothing changes."""
    from fullprint import pixels
    g = lab > 0
    if not g.any():
        return lab
    wall = cv2.dilate((lines > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    dout = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3)
    # the neck opening: the part of the garment's convex hull it does not fill, deep inside the hull. A collar strip
    # lies along it; a strip the shoulder seam cuts off along the shoulder's outline (on the hull) does not.
    cs, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(lab.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
    dip = (hull > 0) & ~g
    deep = dip & (cv2.distanceTransform(hull, cv2.DIST_L2, 3) >= NECK_DEPTH)
    nd, dcc = cv2.connectedComponents(dip.astype(np.uint8), connectivity=8)
    opening = np.isin(dcc, [k for k in np.unique(dcc[deep]) if k]) if deep.any() else np.zeros_like(g)
    near_open = cv2.dilate(opening.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rim = g & (cv2.dilate((~g).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)  # garment px on the outline
    faces_open = np.zeros_like(g)
    if rim.any():
        _, near = cv2.distanceTransformWithLabels((~rim).astype(np.uint8), cv2.DIST_L2, 3,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        ry, rx = np.nonzero(rim)  # DIST_LABEL_PIXEL numbers the zero px in row-major order, from 1
        lut = np.zeros(len(ry) + 1, bool)
        lut[1:] = near_open[ry, rx]
        faces_open = lut[near]
    out = lab.copy()
    for name, parents in pixels.BAND_SEWN.items():
        if name != "collar" or name not in pixels.NAMES or not opening.any():
            continue
        v = pixels.NAMES.index(name) + 1
        band = lab == v
        if not band.any():
            continue
        pv = [pixels.NAMES.index(p) + 1 for p in parents if p in pixels.NAMES]
        host = np.isin(lab, pv) & ~wall
        if not host.any():
            continue
        n, cc = cv2.connectedComponents((host | (band & ~wall)).astype(np.uint8), connectivity=4)
        sizes = np.bincount(cc[host], minlength=n)
        sizes[0] = 0
        bulk = int(sizes.argmax())
        for k in np.unique(cc[band & ~wall]):
            if k in (0, bulk):
                continue
            new = (cc == k) & host
            if new.sum() < 8 or new.sum() > BAND_SHARE * host.sum() or dout[new].max() > BAND_REACH:
                continue
            # only the px whose nearest outline px faces the neck opening: the strip a shoulder seam cuts off along
            # the shoulder's outline (on the hull) is joined to the collar strip at its tip, but is no collar
            new &= faces_open
            if new.sum() >= 8:
                out[new] = v
    return out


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
