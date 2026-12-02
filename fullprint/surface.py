"""The flat print of a piece laid along its real shape in the photo (a mesh's `rest`), so a design bends with the body.

A mesh's rest used to be its photo position scaled to pattern units: the design was the photo seen flat - a stripe
ran straight across a bent arm, and a body seen side-on kept its full width. Here each tube-like piece (sleeves,
body) gets coordinates along its own centre line instead:

- the centre line: the piece's mask cut into bands along its length (geodesic distance from its top end, so it
  follows a bent elbow or a leaning torso), each band's centroid, smoothed;
- u (down the pattern) = arc length along that line, from the end nearest the neck (a sleeve: the shoulder);
- v (across) = the signed distance from the line, unwrapped round a cylinder of the band's half width
  (v' = w asin(v / w)): the fabric turning away at the sides gets more pattern than its photo width - the design
  compresses there, as on a real arm or chest.

Ribs (collar, cuffs, hem) and flat pieces (pocket, hood) keep the photo's flat rest."""
from collections import deque

import cv2
import numpy as np

TUBES = ("F", "B", "L", "R")


def _geodesic(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """Steps from `seed` (row, col) inside `mask` (4-connected BFS); -1 outside or unreachable."""
    h, w = mask.shape
    dist = np.full((h, w), -1, np.int32)
    if not mask[seed]:
        return dist
    dist[seed] = 0
    q = deque([seed])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and dist[yy, xx] < 0:
                dist[yy, xx] = d
                q.append((yy, xx))
    return dist


def centre_line(mask: np.ndarray, toward: tuple[float, float], step: float = 6.0, k: int = 4):
    """(points (n, 2) x, y photo px from the end nearest `toward` to the other, half widths (n,)) or None."""
    small = cv2.resize(mask.astype(np.uint8), (max(1, mask.shape[1] // k), max(1, mask.shape[0] // k)),
                       interpolation=cv2.INTER_NEAREST) > 0
    n, cc, st, _ = cv2.connectedComponentsWithStats(small.astype(np.uint8), connectivity=4)
    if n < 2:
        return None
    small = cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(small)
    if len(ys) < 20:
        return None
    start = (int(ys[len(ys) // 2]), int(xs[len(xs) // 2]))
    d0 = _geodesic(small, start)
    a = np.unravel_index(int(np.argmax(d0)), d0.shape)          # one end
    da = _geodesic(small, a)
    b = np.unravel_index(int(np.argmax(da)), da.shape)          # the other end
    tx, ty = toward[0] / k, toward[1] / k
    if (b[1] - tx) ** 2 + (b[0] - ty) ** 2 < (a[1] - tx) ** 2 + (a[0] - ty) ** 2:
        a, b = b, a
        da = _geodesic(small, a)
    g = da[ys, xs].astype(np.float64)
    total = g.max()
    if total < 3:
        return None
    nb = max(4, int(total * k / step))
    edges = np.linspace(0, total + 1e-6, nb + 1)
    pts, half = [], []
    for i in range(nb):
        sel = (g >= edges[i]) & (g < edges[i + 1])
        if sel.sum() < 2:
            continue
        cx, cy = xs[sel].mean(), ys[sel].mean()
        pts.append((cx * k + k / 2, cy * k + k / 2))
    pts = np.asarray(pts, np.float64)
    if len(pts) < 3:
        return None
    sig = max(1.0, len(pts) / 25)
    from scipy.ndimage import gaussian_filter1d
    pts = np.stack([gaussian_filter1d(pts[:, 0], sig, mode="nearest"), gaussian_filter1d(pts[:, 1], sig, mode="nearest")], -1)
    return pts


def _project(p: np.ndarray, line: np.ndarray):
    """For points p (m, 2): arc length along `line` (beyond its ends: continued along the end segment) and the
    signed distance from it (+ = right of the direction of travel: travelling down the image, its right)."""
    seg = line[1:] - line[:-1]
    ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    cum = np.concatenate([[0], np.cumsum(ln)])
    d = p[:, None, :] - line[None, :-1, :]
    t_raw = (d * seg[None]).sum(-1) / (ln ** 2)[None]
    t = np.clip(t_raw, 0, 1)
    q = line[None, :-1, :] + t[..., None] * seg[None]
    i = np.argmin(np.linalg.norm(p[:, None, :] - q, axis=-1), axis=1)
    r = np.arange(len(p))
    tt = t[r, i]
    first, last = (i == 0) & (t_raw[r, i] < 0), (i == len(seg) - 1) & (t_raw[r, i] > 1)
    tt = np.where(first | last, t_raw[r, i], tt)  # unclamped at the ends
    s = cum[i] + tt * ln[i]
    tang = seg[i] / ln[i][:, None]
    off = p - (line[i] + tt[:, None] * seg[i])
    v = tang[:, 1] * off[:, 0] - tang[:, 0] * off[:, 1]
    return s, v


def body_line(mask: np.ndarray, step: int = 12) -> np.ndarray | None:
    """A body's centre line, top to bottom: the middle of each band of rows (between its outer edges - a hand or a
    hole inside does not pull it), smoothed. A body is wide, not long: its geodesic ends are its shoulders."""
    ys = np.nonzero(mask.any(1))[0]
    if len(ys) < 3 * step:
        return None
    pts = []
    for y0 in range(int(ys.min()), int(ys.max()) + 1, step):
        band = mask[y0:y0 + step]
        cols = np.nonzero(band.any(0))[0]
        if len(cols) < 4:
            continue
        pts.append(((cols.min() + cols.max()) / 2, y0 + band.shape[0] / 2))
    if len(pts) < 3:
        return None
    pts = np.asarray(pts, np.float64)
    # a straight axis (a leaning torso tilts it): the middles wander with the waist, a hand on the hip, a hem's
    # flare, and a curved axis there fanned the stripes out
    a, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
    y = np.linspace(pts[0, 1], pts[-1, 1], 24)
    return np.stack([a * y + b, y], -1)


def unwrap(mask: np.ndarray, verts: np.ndarray, toward: tuple[float, float], wrap: float = 1.0, body: bool = False):
    """Rest coordinates (photo px units, before / px_per_unit) for mesh vertices `verts` (n, 2) of a tube-like
    piece, or None when the piece has no usable centre line. `wrap` 0..1: how much of the cylinder unwrap."""
    if not body:  # a short sleeve is a wide flap seen flat, not a tube: kept as in the photo
        ys, xs = np.nonzero(mask)
        (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], -1).astype(np.float32))
        if max(rw, rh) < 1.9 * max(min(rw, rh), 1.0):
            return None
    line = body_line(mask) if body else centre_line(mask, toward)
    if line is None:
        return None
    # the line carried on past both ends (its band centroids stop short of the tips): no vertex lies beyond it
    for end, nxt in ((0, 1), (-1, -2)):
        t = line[end] - line[nxt]
        t = t / (np.linalg.norm(t) + 1e-9)
        ext = line[end] + t * max(mask.shape) * 0.15
        line = np.vstack([ext[None], line]) if end == 0 else np.vstack([line, ext[None]])
    s, v = _project(verts, line)
    # the half width at each place along the line: the widest |v| of the vertices in a window of s, smoothed
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    nb = 40
    edges = np.linspace(s.min(), s.max() + 1e-6, nb + 1)
    k = np.clip(np.digitize(s, edges) - 1, 0, nb - 1)
    prof = np.zeros(nb)
    for i in range(nb):
        if (k == i).any():
            prof[i] = np.abs(v[k == i]).max()
    med = float(np.median(prof[prof > 0])) if (prof > 0).any() else 1.0
    # the ends of a piece are thin slivers of the line's span (a cuff end cut on the slant): their half width
    # would be tiny and the unwrap there fans out - a floor at most of the typical width
    prof = gaussian_filter1d(maximum_filter1d(np.maximum(prof, 0.85 * med), 9), 2.0)
    hw = np.maximum(prof[k] * 1.05, np.abs(v) * 1.001 + 1e-6)
    length = s.max() - s.min()
    if not body and length < 2.0 * 2 * med:  # a short, wide piece (a short sleeve): no tube to follow, kept flat
        return None
    vv = hw * np.arcsin(np.clip(v / hw, -1, 1))
    v2 = (1 - wrap) * v + wrap * vv
    return np.stack([v2, s], -1)


def unwrap_template(t, masks: dict, anchor: tuple[float, float], wrap: float = 1.0) -> list[str]:
    """Each tube piece of template `t` (its TriMesh rest) laid along its own centre line; its rest stays centred
    where it was (a pattern design still lines up roughly across pieces). Returns the pieces changed."""
    from fullprint.template import TriMesh
    done = []
    body_h = 0.0
    if "F" in masks and masks["F"].any():
        yy = np.nonzero(masks["F"].any(1))[0]
        body_h = float(yy.max() - yy.min())
    for layer in t.layers:
        if layer.piece not in TUBES or not isinstance(layer.mesh, TriMesh) or layer.piece not in masks:
            continue
        if layer.piece in ("L", "R") and body_h:  # a short sleeve (shorter than ~half the body): a flap, kept flat
            ys, xs = np.nonzero(masks[layer.piece])
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], -1).astype(np.float32))
            if max(rw, rh) < 0.55 * body_h:
                continue
        m = layer.mesh
        base = np.asarray(m.base, np.float64)
        uv = unwrap(masks[layer.piece] > 0, base, anchor, wrap, body=layer.piece in ("F", "B"))
        if uv is None:
            continue
        old = np.asarray(m.rest, np.float64)
        scale = np.median(np.linalg.norm(old - old.mean(0), axis=1)) / max(
            np.median(np.linalg.norm(base - base.mean(0), axis=1)), 1e-9)  # pattern units per photo px
        new = uv * scale
        new = new - new.mean(0) + old.mean(0)
        m.rest = [(round(float(x), 5), round(float(y), 5)) for x, y in new]
        done.append(layer.piece)
    return done
