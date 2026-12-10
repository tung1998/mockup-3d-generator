"""A cap as a solid with a few numbers, not a mesh dragged point by point (the person: "mũ thì nó như trên khối cầu
và đường cong cố định, không nhăn ... chỉ dùng các công thức dịch chuyển ảnh toán học ... xoay trái phải trên dưới
xyz").

The crown is half a superellipsoid (radius `a` round the head, height `c`, `square` how boxy); its front panel is a gore: the template's
height runs up a meridian (by arc length), its width across between the two side seams, which are meridians at
+-lam_side (the bottom edge's half width / a), the V dart sewn shut. The brim is the flat template bent round a front-to-back axis
(radius `bend`: its sides fall, nothing stretches), its front tipped down by `tilt`, the U notch's deepest point on
the head's front.

The camera turns the solid (yaw left/right, pitch up/down, roll), sees it in perspective (`persp` = a / distance) and
lays it on the photo (`scale`, `tx`, `ty`). `fit` finds these numbers from the photo's crown and brim masks; the
person or the agent may set any of them by hand (cap_pose)."""
from __future__ import annotations

import numpy as np

PARAMS = ("yaw", "pitch", "roll", "scale", "tx", "ty", "a", "c", "square", "tilt", "bend", "drop", "persp")
# angles in degrees; a, c in template px (head radius, crown height); scale photo px per template px
DEFAULT = {"yaw": 0.0, "pitch": 10.0, "roll": 0.0, "scale": 0.3, "tx": 0.0, "ty": 0.0, "a": 1090.0, "c": 1600.0,
           "tilt": 15.0, "bend": 1500.0, "persp": 0.15, "square": 2.0, "drop": 0.0}
MISS = 3.0
TOP_W = 20.0  # the fit: the crown top landmark, per (px / ds)^2
# the fit: a photo px of the piece the model leaves bare weighs MISS model px past the mask
BOUNDS = {"yaw": (-80, 80), "pitch": (-45, 60), "roll": (-30, 30), "scale": (0.02, 5), "tx": (-1e5, 1e5),
          "ty": (-1e5, 1e5), "a": (700, 3000), "c": (600, 3000), "tilt": (-20, 70), "bend": (400, 20000),
          "persp": (0.0, 0.6), "square": (2.0, 6.0), "drop": (-250.0, 250.0)}


# --- the template's pieces as the model needs them --------------------------------------------------------------
class Crown:
    """The crown's template outline with its dart shut: per height its centre and half width."""

    def __init__(self, polygon, box):
        from fullprint import printfile
        P, bx, self.dart = printfile._dart_shut(polygon, box)
        self.P = np.asarray(P, np.float64)
        self.bottom = float(self.P[:, 1].max())
        self.top = float(self.P[:, 1].min())
        ys = np.linspace(self.top, self.bottom, 256)
        lo, hi = [], []
        for y in ys:
            xs = _cross(self.P, y)
            lo.append(xs.min() if len(xs) else np.nan)
            hi.append(xs.max() if len(xs) else np.nan)
        lo, hi = np.array(lo), np.array(hi)
        ok = np.isfinite(lo)
        self.ys = ys[ok]
        self.cx = (lo[ok] + hi[ok]) / 2
        self.hw = np.maximum((hi[ok] - lo[ok]) / 2, 1.0)
        self.hw0 = float(self.hw[-1])  # the bottom edge's half width
        # the bottom edge (curved on the flat panel: it lies level round the head) per column
        xs = np.linspace(self.P[:, 0].min(), self.P[:, 0].max(), 256)
        yb = []
        for x in xs:
            ys_ = _cross(self.P[:, ::-1], x)
            yb.append(ys_.max() if len(ys_) else np.nan)
        yb = np.array(yb)
        ok = np.isfinite(yb)
        self.bx, self.by = xs[ok], yb[ok]

    def xyz(self, pts, a: float, c: float, square: float = 2.0) -> np.ndarray:
        pts = np.asarray(pts, np.float64)
        yb = np.interp(pts[:, 0], self.bx, self.by)  # the bottom edge below the point: height 0 all along it
        s = yb - pts[:, 1]  # height up the panel
        y = np.clip(pts[:, 1], self.ys[0], self.ys[-1])
        cx = np.interp(y, self.ys, self.cx)
        hw = np.interp(y, self.ys, self.hw)
        u = (pts[:, 0] - cx) / hw
        lam = u * self.hw0 / a  # the side seams: meridians at +-hw0 / a
        # the panel's height laid up the whole meridian, bottom to the button (by arc length, scaled): a panel taller
        # than the quarter ellipse piled its top rows on the button and the outline looped over the top
        cum, R, Z = _meridian(a, c, square)
        k = cum[-1] / np.maximum(yb - self.top, 1.0)
        r = np.interp(s * k, cum, R)
        # below the bottom edge (the print's bleed, the lattice's pad) the side runs straight down: clamped there, the
        # pad collapsed onto the bottom line and the inverse smeared the bottom row down
        y = np.where(s < 0, s * k, np.interp(s * k, cum, Z))
        return np.c_[r * np.sin(lam), y, r * np.cos(lam)]


class Brim:
    """The brim's template: its inner edge (the U notch sewn round the head) as a polyline with arc length from its
    middle."""

    def __init__(self, polygon, box):
        P = np.asarray(polygon, np.float64)
        ymin = P[:, 1].min()
        h = np.ptp(P[:, 1])
        # the notch: the outline's stretch between the two top corners that dips down (not the outer sides)
        top = np.flatnonzero(P[:, 1] - ymin < 0.03 * h)
        n = len(P)
        best = None
        for i in top:
            for j in top:
                if i == j:
                    continue
                k = (j - i) % n
                seg = P[(i + np.arange(k + 1)) % n]
                if k < 3:
                    continue
                depth = seg[:, 1].max() - ymin
                inside = seg[1:-1, 0].min() > P[:, 0].min() + 0.05 * np.ptp(P[:, 0]) and \
                    seg[1:-1, 0].max() < P[:, 0].max() - 0.05 * np.ptp(P[:, 0])
                if inside and (best is None or depth > best[0]):
                    best = (depth, seg)
        if best is None:
            raise ValueError("brim: no notch")
        N = best[1]
        if N[0, 0] > N[-1, 0]:
            N = N[::-1]
        # densified
        d = []
        for p, q in zip(N[:-1], N[1:]):
            m = max(1, int(np.hypot(*(q - p)) // 4))
            d.append(p + np.linspace(0, 1, m, endpoint=False)[:, None] * (q - p))
        d.append(N[-1:])
        self.N = np.vstack(d)
        cum = np.r_[0, np.cumsum(np.hypot(*np.diff(self.N, axis=0).T))]
        self.arc = cum - cum[-1] / 2  # signed, 0 at the middle
        self.length = float(cum[-1])
        self.mid = self.N[int(np.argmax(self.N[:, 1]))]  # the notch's deepest point: the front of the head
        from scipy.spatial import cKDTree
        self.kd = cKDTree(self.N)

    def xyz(self, pts, a: float, tilt: float, bend: float, drop: float = 0.0) -> np.ndarray:
        """The brim is a flat sheet: bent round a front-to-back axis (radius `bend`, the sides fall: isometric, no
        stretch), its front tipped down by `tilt`, the notch's middle on the head's front (0, 0, a)."""
        pts = np.asarray(pts, np.float64)
        u = pts[:, 0] - self.mid[0]
        w = pts[:, 1] - self.mid[1]  # forward (the template's down)
        R = max(bend, 1.0)
        X = R * np.sin(u / R)
        Y = -R * (1 - np.cos(u / R)) - drop
        tb = np.radians(tilt)
        Y2 = Y - w * np.sin(tb)
        Z2 = w * np.cos(tb)
        return np.c_[X, Y2, a + Z2]


def _cross(P: np.ndarray, y: float) -> np.ndarray:
    Q = np.roll(P, -1, 0)
    y0, y1 = P[:, 1], Q[:, 1]
    m = (np.minimum(y0, y1) <= y) & (np.maximum(y0, y1) > y)
    t = (y - y0[m]) / (y1[m] - y0[m])
    return P[m, 0] + t * (Q[m, 0] - P[m, 0])


def _meridian(a: float, c: float, square: float = 2.0, n: int = 512):
    """The crown's profile, bottom to top: (arc length, radius, height) at n points of the superellipse
    (r / a)^square + (y / c)^square = 1 (2: an ellipse; more: boxier, the sides up straight and the top flat)."""
    tt = np.linspace(0, np.pi / 2, n)
    e = 2.0 / max(square, 1.0)
    R = a * np.cos(tt) ** e
    Z = c * np.sin(tt) ** e
    cum = np.r_[0, np.cumsum(np.hypot(np.diff(R), np.diff(Z)))]
    return cum, R, Z


# --- the camera ---------------------------------------------------------------------------------------------------
def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def project(X: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(photo px (n, 2), depth toward the camera (n,)) of model points X (x right, y up, z toward the camera)."""
    Xr = X @ rotation(p["yaw"], p["pitch"], p["roll"]).T
    D = p["a"] / max(p["persp"], 1e-6)
    w = 1.0 / np.maximum(1 - Xr[:, 2] / D, 0.05) if p["persp"] > 0 else np.ones(len(Xr))
    xy = np.c_[Xr[:, 0] * w, -Xr[:, 1] * w] * p["scale"] + (p["tx"], p["ty"])
    return xy, Xr[:, 2]


# --- a piece's template points as a lattice of triangles ---------------------------------------------------------
def lattice(polygon, n: int = 48, pad: float = 0.0, closed: Crown | None = None):
    """(points (k, 2), triangles (m, 3), inside (m,) bool) over the piece's box (padded by `pad` of its size)."""
    import cv2
    P = closed.P if closed is not None else np.asarray(polygon, np.float64)
    lo, hi = P.min(0), P.max(0)
    sz = hi - lo
    lo, hi = lo - pad * sz, hi + pad * sz
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    pts = np.c_[gx.ravel(), gy.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    cen = pts[tris].mean(1)
    poly = P.astype(np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in cen])
    return pts, tris, inside


def piece_xyz(name: str, model, pts, p: dict) -> np.ndarray:
    if name == "crown":
        return model.xyz(pts, p["a"], p["c"], p.get("square", 2.0))
    return model.xyz(pts, p["a"], p["tilt"], p["bend"], p.get("drop", 0.0))


def visible(xy: np.ndarray, tris: np.ndarray, sign: float) -> np.ndarray:
    """Triangles facing the camera: their winding on the photo as the template's (`sign`: the template's)."""
    u, v = xy[tris[:, 1]] - xy[tris[:, 0]], xy[tris[:, 2]] - xy[tris[:, 0]]
    return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * sign > 0


# --- the fit ------------------------------------------------------------------------------------------------------
def _models(spec: dict) -> dict:
    pcs = spec["pieces"]
    out = {}
    if "crown" in pcs:
        out["crown"] = Crown(pcs["crown"]["polygon"], pcs["crown"]["box"])
    if "brim" in pcs:
        out["brim"] = Brim(pcs["brim"]["polygon"], pcs["brim"]["box"])
    return out


def silhouette(spec_models: dict, grids: dict, p: dict, shape, ds: int = 4) -> dict:
    """{piece: (H/ds, W/ds) uint8 mask} of each piece's visible template, projected."""
    import cv2
    H, W = shape[0] // ds, shape[1] // ds
    out = {}
    for name, m in spec_models.items():
        pts, tris, inside = grids[name]
        X = piece_xyz(name, m, pts, p)
        xy, _ = project(X, p)
        t = tris[inside]
        vis = visible(xy, t, 1.0 if name == "crown" else 1.0)
        img = np.zeros((H, W), np.uint8)
        polys = (xy[t[vis]] / ds).round().astype(np.int32)
        if len(polys):
            cv2.fillPoly(img, list(polys), 1)
        out[name] = img
    return out


def fit(spec: dict, labels: np.ndarray, start: dict | None = None, ds: int = 4) -> dict:
    """The pose and shape that lay the template's crown and brim on the photo's (labels.png masks): least squares
    between the blurred projected silhouettes and the blurred photo masks, from a few yaw starts."""
    import cv2
    from scipy.optimize import minimize
    from fullprint.layers import NAMES
    models = _models(spec)
    if not models:
        raise ValueError("no crown or brim in the template")
    grids = {k: lattice(None if k == "crown" else spec["pieces"][k]["polygon"], 28,
                        closed=m if k == "crown" else None) for k, m in models.items()}
    H, W = labels.shape[:2]
    small = {}
    for k in models:
        m = (labels == NAMES.index(k) + 1).astype(np.float32)
        small[k] = cv2.GaussianBlur(cv2.resize(m, (W // ds, H // ds), interpolation=cv2.INTER_AREA), (0, 0), 2)
    # the start: the crown's mask box
    ys, xs = np.nonzero(labels == NAMES.index("crown") + 1) if "crown" in models else np.nonzero(labels > 0)
    p0 = dict(DEFAULT, **(start or {}))
    if start is None:
        cw = np.ptp(xs) if len(xs) else W / 3
        cr = models.get("crown")
        p0["scale"] = float(cw / (2 * (cr.hw0 if cr else 1213)) * 1.1)
        p0["tx"] = float(xs.mean()) if len(xs) else W / 2
        p0["ty"] = float(ys.max()) if len(ys) else H / 2
    keys = [k for k in PARAMS if not (start or {}).get("_fixed", {}).get(k)]

    def unpack(v):
        q = dict(p0)
        q.update(dict(zip(keys, v)))
        for k, (lo, hi) in BOUNDS.items():
            q[k] = float(np.clip(q[k], lo, hi))
        return q

    # the crown's top (its dart shut at the button) on the photo crown's top: the silhouettes alone let the dome
    # stand taller than the photo's and the top rows went off it (CR3..CR16 unseen)
    top_ph = None
    if "crown" in models and len(xs):
        cxm = np.median(xs)
        near = np.abs(xs - cxm) < 0.1 * max(np.ptp(xs), 1)
        top_ph = np.array([cxm, ys[near].min() if near.any() else ys.min()], np.float64)
        cr = models["crown"]
        top_t = np.array([[float(cr.cx[0]), cr.top]])

    def cost(v):
        q = unpack(v)
        sil = silhouette(models, grids, q, labels.shape, ds)
        e = 0.0
        if top_ph is not None:
            pt, _ = project(piece_xyz("crown", cr, top_t, q), q)
            e += TOP_W * float(((pt[0] - top_ph) / ds) @ ((pt[0] - top_ph) / ds))
        for k in models:
            pr = cv2.GaussianBlur(sil[k].astype(np.float32), (0, 0), 2)
            d = pr - small[k]
            # cloth the model leaves bare prints nothing there (MISS times worse than the model past the mask, which
            # the mask cuts off anyway)
            e += float((np.where(d < 0, MISS, 1.0) * d * d).sum())
        return e

    best = None
    yaws = [p0["yaw"]] if start is not None else [-40.0, -15.0, 0.0, 15.0, 40.0]
    for y0 in yaws:
        q0 = dict(p0, yaw=y0)
        v0 = np.array([q0[k] for k in keys], np.float64)
        r = minimize(cost, v0, method="Powell", options={"maxiter": 4000, "xtol": 1e-3, "ftol": 1e-4})
        if best is None or r.fun < best[0]:
            best = (r.fun, unpack(r.x))
    out = best[1]
    out["cost"] = best[0]
    return out


# --- the map the render and the grid use --------------------------------------------------------------------------
def template_at(spec: dict, piece: str, p: dict, photo_pts: np.ndarray, n: int = 160) -> np.ndarray:
    """Template canvas px (the crown's with its dart open again) at photo points, through the posed model: the
    template's lattice (padded past its outline) projected, its triangles facing the camera kept, inverted."""
    from scipy.interpolate import griddata
    from fullprint import printfile
    models = _models(spec)
    m = models[piece]
    pts, tris, _ = lattice(None if piece == "crown" else spec["pieces"][piece]["polygon"], n, pad=0.12,
                           closed=m if piece == "crown" else None)
    xy, z = project(piece_xyz(piece, m, pts, p), p)
    keep = np.zeros(len(pts), bool)
    keep[np.unique(tris[visible(xy, tris, 1.0)])] = True
    q = np.asarray(photo_pts, np.float64)
    T = griddata(xy[keep], pts[keep], q, method="linear")
    bad = ~np.isfinite(T).all(1)
    if bad.any():
        T[bad] = griddata(xy[keep], pts[keep], q[bad], method="nearest")
    if piece == "crown" and m.dart is not None:
        T = printfile.dart_close(T, m.dart, inverse=True)
    # past the cut line the print file's bleed goes on (the piece's own squares). Past the piece's box it is held on
    # the box's edge (clamped: taking it a fixed way inside the outline turned the strip past the box's edge back on
    # itself, a flipped band along the crown's bottom; clamped a margin inside, the top rows by the button smeared);
    # in another piece's outline (the crown's box overlaps the brim's: BR35 printed on the crown's side) it goes onto
    # its own outline
    from scipy.spatial import cKDTree
    own = np.asarray(spec["pieces"][piece]["polygon"], np.float64)
    bx, by, bw, bh = spec["pieces"][piece]["box"]
    T = np.c_[np.clip(T[:, 0], bx, bx + bw), np.clip(T[:, 1], by, by + bh)]
    bad = np.zeros(len(T), bool)
    for other, part in spec["pieces"].items():
        if other == piece or not part.get("polygon"):
            continue
        bad |= _inside(part["polygon"], T)
    if bad.any():
        dense = np.vstack([a + np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) // 3)), endpoint=False)[:, None] * (b - a)
                           for a, b in zip(own, np.roll(own, -1, 0))])
        _, j = cKDTree(dense).query(T[bad])
        T[bad] = dense[j]
    return T


def _inside(polygon, pts, step: float = 2.0) -> np.ndarray:
    """Points inside a polygon (canvas px), on a raster of `step` px (a per-point test took seconds on 16k points)."""
    import cv2
    P = np.asarray(polygon, np.float64)
    lo = P.min(0) - 2 * step
    sz = np.ceil((P.max(0) + 2 * step - lo) / step).astype(int) + 1
    img = np.zeros((sz[1], sz[0]), np.uint8)
    cv2.fillPoly(img, [((P - lo) / step).round().astype(np.int32)], 1)
    q = ((np.asarray(pts, np.float64) - lo) / step).round()
    ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < sz[0]) & (q[:, 1] < sz[1])
    out = np.zeros(len(q), bool)
    qi = q[ok].astype(int)
    out[ok] = img[qi[:, 1], qi[:, 0]] > 0
    return out


PIECES = ("crown", "brim")  # the pieces the model maps (the brim's underside keeps the machine's fit)


def _spread(tris: np.ndarray, n: int, fixed: np.ndarray, values: np.ndarray) -> np.ndarray:
    """A harmonic field over the mesh: `values` at the `fixed` vertices, every other vertex the mean of its
    neighbours (no bumps inside)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.setdiff1d(np.arange(n), fixed)
    out = np.zeros((n, values.shape[1]))
    out[fixed] = values
    if len(free):
        rhs = -L[free][:, fixed] @ values
        Lf = L[free][:, free].tocsc()
        for d in range(values.shape[1]):
            out[free, d] = spsolve(Lf, rhs[:, d])
    return out


def vertex_template(spec: dict, piece: str, p: dict, mesh, pin: bool = True) -> np.ndarray:
    """Template canvas px (the crown's dart sewn shut) at the piece's mesh vertices through the posed model; `pin`:
    its edge vertices pinned onto the model's outline (edge_pins) and the difference spread smoothly inward, so the
    seam lies on the photo piece's edge while the inside keeps the model's curve."""
    from fullprint import printfile
    m = _models(spec)[piece]
    P, tris = mesh.verts(), mesh.tris()
    V = template_at(spec, piece, p, P)
    if piece == "crown" and m.dart is not None:
        V = printfile.dart_close(V, m.dart)
    if not pin:
        return V
    idx, E = edge_pins(spec, piece, p, mesh)
    # a vertex past the model's projection (above the dome's top as the model sees it) reads a clamped, meaningless
    # template point; pinned from there, the correction spread a mirrored patch round the dart (cap01: 300-700 px)
    near = np.hypot(*(E - V[idx]).T) <= 2 * PIN_PX.get(piece, 20.0) / max(p["scale"], 1e-3)
    idx, E = idx[near], E[near]
    if not len(idx):
        return V
    return V + _spread(tris, len(P), idx, E - V[idx])


def piece_map(spec: dict, piece: str, p: dict, mesh, grid: int = 128) -> np.ndarray:
    """The render's map of a piece through the posed model: (grid, grid, 2) template canvas px at the piece's uv
    lattice (as printfile.harmonic_map), C1-smooth between the vertices."""
    from scipy.interpolate import CloughTocher2DInterpolator
    from fullprint import printfile
    m = _models(spec)[piece]
    uv, tris = mesh.uvs(), mesh.tris()
    V = vertex_template(spec, piece, p, mesh)
    lo, hi = uv.min(0), uv.max(0)
    g = np.linspace(0, 1, grid)
    qq = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * (hi - lo) + lo
    k, bary = printfile._locate(uv, tris, qq)
    out = (bary[..., None] * V[tris[k]]).sum(1)
    sm = CloughTocher2DInterpolator(uv, V)(qq)
    ok = np.isfinite(sm).all(1)
    out[ok] = sm[ok]
    if piece == "crown" and m.dart is not None:
        out = printfile.dart_close(out, m.dart, inverse=True)
    return out.reshape(grid, grid, 2)


def piece_grid(spec: dict, piece: str, p: dict, box, cols: int, rows: int, mesh=None) -> np.ndarray:
    """Step 3's grid through the posed model: (n, 2) photo px of each template lattice node. With the mesh: through
    vertex_template (the same map the render uses), nodes off the piece carried on smoothly; without: the nodes
    projected."""
    from fullprint import printfile
    m = _models(spec)[piece]
    polygon = spec["pieces"][piece]["polygon"]
    bx, by, bw, bh = box
    dart = printfile.dart_box(polygon, box) if piece == "crown" else None
    st = printfile.lattice_open(printfile.grid_st(cols, rows), dart) * (bw, bh) + (bx, by)
    if piece == "crown" and m.dart is not None:
        st = printfile.dart_close(st, m.dart)
    if mesh is None:
        xy, _ = project(piece_xyz(piece, m, st, p), p)
        return xy
    V = vertex_template(spec, piece, p, mesh)
    tris, photo = mesh.tris(), mesh.verts()
    k, bary = printfile._locate(V, tris, st)
    out = (bary[..., None] * photo[tris[k]]).sum(1)
    outside = bary.min(1) < -1e-6
    if outside.any():
        from scipy.interpolate import RBFInterpolator
        sub = np.arange(0, len(V), max(1, len(V) // 400))
        f = RBFInterpolator(V[sub], photo[sub], kernel="thin_plate_spline", smoothing=1.0)
        out[outside] = f(st[outside])
    return out


def outline(spec: dict, piece: str, step: float = 8.0) -> np.ndarray:
    """The piece's template outline (the crown's with its dart shut), a point every `step` canvas px."""
    m = _models(spec)[piece]
    P = m.P if piece == "crown" else np.asarray(spec["pieces"][piece]["polygon"], np.float64)
    out = [a + np.linspace(0, 1, max(1, int(np.hypot(*(b - a)) // step)), endpoint=False)[:, None] * (b - a)
           for a, b in zip(P, np.roll(P, -1, 0))]
    return np.vstack(out)


def photo_edges(labels: np.ndarray) -> dict:
    """{piece: (n, 2) photo px of its mask's outline} for the crown and brim."""
    import cv2
    from fullprint.layers import NAMES
    out = {}
    for k in PIECES:
        m = (labels == NAMES.index(k) + 1).astype(np.uint8)
        if m.sum() < 50:
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0, :].astype(np.float64)
        out[k] = c[:: max(1, len(c) // 600)]
    return out


REFINE_FREE = ("yaw", "pitch", "roll", "scale", "tx", "ty", "a", "c", "square", "tilt", "bend", "drop")
REFINE_STARTS = ((0.0, 0.0), (-8.0, 0.0), (8.0, 0.0), (0.0, 8.0))  # (yaw, pitch) degrees added to the start
REFINE_HUBER = 10.0  # photo px: an edge point farther off (a finger over the edge) counts less


def refine(spec: dict, p: dict, labels: np.ndarray) -> dict:
    """The pose whose projected outlines lie on the photo pieces' outlines (both ways: each template outline point
    to the nearest photo edge point and back; Huber, photo px), from `p` and a few turns round it. (A button landmark
    "the crown's top above its middle column" is wrong on a 3/4 view: cap02q34 slid to a wrong turn.) The silhouette fit left the model's side
    20-30 px off the photo's edge and the seam pinned there folded the print."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    models = _models(spec)
    edges = photo_edges(labels)
    use = [k for k in models if k in edges]
    if not use:
        return dict(p)
    lines = {k: outline(spec, k, 16.0) for k in use}
    trees = {k: cKDTree(edges[k]) for k in use}
    keys = list(REFINE_FREE)
    h = REFINE_HUBER

    def hub(r):
        return float(np.where(r < h, r * r / 2, h * (r - h / 2)).mean())

    def unpack(v):
        q = dict(p)
        q.update(dict(zip(keys, v)))
        for k, (lo, hi) in BOUNDS.items():
            q[k] = float(np.clip(q[k], lo, hi))
        return q

    def cost(v):
        q = unpack(v)
        e = 0.0
        for k in use:
            xy, _ = project(piece_xyz(k, models[k], lines[k], q), q)
            d1, _ = trees[k].query(xy)
            d2, _ = cKDTree(xy).query(edges[k])
            e += hub(d1) + hub(d2)
        return e

    v0 = np.array([p[k] for k in keys], np.float64)
    best = None
    # a few starts round the silhouette fit's turn: from one start alone Powell slid into a wrong turn (cap02q34's
    # yaw lost, the edge cost 490 -> 850)
    for dy, dp in REFINE_STARTS:
        v = v0.copy()
        v[keys.index("yaw")] += dy
        v[keys.index("pitch")] += dp
        r = minimize(cost, v, method="Powell", options={"maxiter": 8000, "xtol": 1e-3, "ftol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    out = unpack(best.x)
    out["edge_cost"] = float(best.fun)
    out["edge_cost0"] = float(cost(v0))
    return out


# photo px: a piece's edge vertex this near the model's outline is pinned onto it. The brim's edge is where fingers
# hold the cap (pinned there, the print was pulled in under the finger); the crown's runs along seams
PIN_PX = {"crown": 90.0, "brim": 20.0}
PIN_FLAT = 0.35  # an outline point whose projected spacing is under this share of the median is not pinned to


def edge_pins(spec: dict, piece: str, p: dict, mesh) -> tuple[np.ndarray, np.ndarray]:
    """(mesh vertex indices, template px with the crown's dart shut) of the piece's edge vertices pinned onto the
    model's outline: each onto the template outline point the model shows nearest it. Edge vertices farther than
    PIN_PX (a finger over the brim) are left free."""
    from scipy.spatial import cKDTree
    from fullprint import printfile
    m = _models(spec)[piece]
    line = outline(spec, piece, 4.0)
    xy, _ = project(piece_xyz(piece, m, line, p), p)
    # the outline seen edge-on (the crown's top by the button: a stretch of it on a few photo px) pins nothing - the
    # nearest point there is as likely the wrong side's, and the print round the dart was mirrored
    step = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    seen = step > PIN_FLAT * np.median(step)
    loop = np.unique(printfile._boundary_loop(mesh.tris()))
    d, j = cKDTree(xy[seen]).query(mesh.verts()[loop])
    ok = d <= PIN_PX.get(piece, 20.0)
    return loop[ok], line[seen][j[ok]]


def clean(p: dict) -> dict:
    """A pose dict with every parameter, clipped to its bounds (unknown keys dropped)."""
    out = {}
    for k in PARAMS:
        v = float(p.get(k, DEFAULT[k]))
        lo, hi = BOUNDS[k]
        out[k] = float(np.clip(v, lo, hi))
    return out


HELP = {
    "yaw": "degrees, turns the cap left / right (+: its front toward the photo's right)",
    "pitch": "degrees, tips it up / down (+: the top toward the camera, the brim down)",
    "roll": "degrees, tilts it in the photo plane",
    "scale": "photo px per template px (the cap's size on the photo)",
    "tx": "photo px: the head's centre at the crown's bottom, across (moves the cap right)",
    "ty": "photo px: the same, down (moves the cap down)",
    "a": "template px: the head's radius (wider: the front panel wraps less far round)",
    "c": "template px: the dome's height (the panel always runs bottom to button; lower: flatter, the top rows less squeezed)",
    "square": "the dome's profile: 2 round (an ellipse), up to 6 boxy (the sides stand up straight, a flat top)",
    "tilt": "degrees the brim's front points down from level",
    "bend": "template px: the brim's curve radius side to side (smaller: more curved; 20000: flat)",
    "drop": "template px the brim sits below (+) / above (-) the crown's bottom edge on the photo",
    "persp": "the head's radius / the camera distance (0: no perspective)",
}
