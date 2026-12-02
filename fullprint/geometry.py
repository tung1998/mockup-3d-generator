"""Piece geometry: the assisted outline (snap to edges), the triangle mesh fitted to an outline, the ARAP solve of
the pins (as PhotoCraft's puppet.rs: Sorkine & Alexa's as-rigid-as-possible, local rotations + one sparse global
solve per iteration) and the seam links between pieces.

All in photo px except `rest` (pattern units = photo px / pxPerUnit when a mesh is built)."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

from fullprint.template import Layer, SeamLink, Template, TriMesh


# --- assisted outline -------------------------------------------------------------------------------------------------------
def edge_map(rgb: np.ndarray, garment: np.ndarray | None = None) -> np.ndarray:
    """0..1 edge strength: the photo's gradient (blurred a little, so fabric texture does not win) plus the
    garment mask's own edge, strongest."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    g = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    g /= max(float(np.percentile(g, 99.5)), 1e-6)
    out = np.clip(g, 0, 1)
    if garment is not None:
        m = cv2.GaussianBlur(garment.astype(np.float32), (0, 0), 1.0)
        mg = np.hypot(cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3))
        out = np.maximum(out, np.clip(mg / max(float(mg.max()), 1e-6), 0, 1) * 1.5)
    return out


def densify(poly: np.ndarray, step: float, closed: bool = True) -> np.ndarray:
    """The polyline resampled every `step` px, its own vertices kept."""
    pts = np.asarray(poly, np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        t = np.arange(n)[:, None] / n
        out.append(a + (b - a) * t)
    if not closed:
        out.append(pts[-1:])
    return np.concatenate(out)


def snap(poly, edges: np.ndarray, radius: float = 10.0, step: float = 4.0, keep: list[bool] | None = None) -> list:
    """A rough outline moved onto the strongest edges nearby (magnetic lasso): each point slides along its normal
    within `radius` px to the best edge (a small pull to stay put), the offsets smoothed along the outline, then
    simplified. `keep`: per input vertex, True = do not move it (a corner the user placed exactly)."""
    pts = densify(np.asarray(poly, np.float64), step)
    n = len(pts)
    if n < 6:
        return [tuple(map(float, p)) for p in poly]
    tangent = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    offs = np.arange(-radius, radius + 0.5, 1.0)
    cand = pts[:, None] + normal[:, None] * offs[None, :, None]
    h, w = edges.shape
    xs = np.clip(cand[..., 0], 0, w - 1).astype(np.float32)
    ys = np.clip(cand[..., 1], 0, h - 1).astype(np.float32)
    score = cv2.remap(edges.astype(np.float32), xs, ys, cv2.INTER_LINEAR) - 0.015 * np.abs(offs)[None]
    best = offs[np.argmax(score, 1)]
    best = np.where(score.max(1) > 0.08, best, 0.0)  # no edge nearby: stay
    k = max(int(round(12 / step)), 1)  # smooth the offsets along the outline (circular median then mean)
    pad = np.concatenate([best[-k:], best, best[:k]])
    med = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(n)])
    pad = np.concatenate([med[-k:], med, med[:k]])
    sm = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), "valid")
    if keep is not None:  # the user's fixed corners: offset 0 there (and the dense points at them)
        src = np.asarray(poly, np.float64)
        for v, fixed in zip(src, keep):
            if fixed:
                sm[np.linalg.norm(pts - v, axis=1) < step * 0.6] = 0
    moved = pts + normal * sm[:, None]
    approx = cv2.approxPolyDP(moved.astype(np.float32).reshape(-1, 1, 2), 1.2, True).reshape(-1, 2)
    return [(round(float(x), 2), round(float(y), 2)) for x, y in approx]


# --- the mesh ---------------------------------------------------------------------------------------------------------------
def build_mesh(poly, density: float, px_per_unit: float) -> TriMesh:
    """A triangle mesh fitted to the outline `poly` (photo px): the outline sampled every `density` px (its
    corners kept), a hexagonal grid inside, Delaunay, the triangles outside the outline dropped."""
    poly = np.asarray(poly, np.float64)
    if len(poly) < 3:
        raise ValueError("an outline needs 3+ points")
    if not 4 <= density <= 400:
        raise ValueError("density: the edge length in px, 4..400")
    ring = densify(poly, density)
    keep = np.ones(len(ring), bool)  # drop near-duplicates
    for i in range(1, len(ring)):
        if np.linalg.norm(ring[i] - ring[i - 1]) < density * 0.25:
            keep[i] = False
    ring = ring[keep]
    contour = poly.astype(np.float32).reshape(-1, 1, 2)
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    dy = density * np.sqrt(3) / 2
    inner = []
    for r, y in enumerate(np.arange(y0 + dy / 2, y1, dy)):
        for x in np.arange(x0 + (density / 2 if r % 2 else 0), x1, density):
            if cv2.pointPolygonTest(contour, (float(x), float(y)), True) > density * 0.45:
                inner.append((x, y))
    pts = np.vstack([ring, np.asarray(inner, np.float64).reshape(-1, 2)])
    tri = Delaunay(pts).simplices
    cent = pts[tri].mean(1)
    inside = np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in cent])
    tri = tri[inside]
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri = tri[np.abs(area) > 1e-6]
    tri = np.where((area[np.abs(area) > 1e-6] < 0)[:, None], tri[:, [0, 2, 1]], tri)  # one orientation
    used = np.unique(tri)
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    pts, tri = pts[used], remap[tri]
    boundary = [int(remap[i]) for i in range(len(ring)) if remap[i] >= 0]
    base = [(round(float(x), 3), round(float(y), 3)) for x, y in pts]
    return TriMesh(base=base, points=base, rest=[(round(x / px_per_unit, 5), round(y / px_per_unit, 5))
                                                 for x, y in base],
                   triangles=[tuple(map(int, t)) for t in tri], boundary=boundary, density=float(density))


# --- ARAP ---------------------------------------------------------------------------------------------------------------------
def locate_in(rest: np.ndarray, tris: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The triangle of `rest` holding point `p` (else the nearest) and its barycentric weights."""
    a, b, c = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    wb = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    wc = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    wa = 1 - wb - wc
    w = np.stack([wa, wb, wc], 1)
    k = int(np.argmax(w.min(1)))  # the containing triangle has min weight >= 0; else the least outside one
    wk = np.clip(w[k], 0, None)
    return tris[k], wk / wk.sum()


def _cot_weights(p: np.ndarray, tris: np.ndarray, n: int):
    """Cotangent weights (clamped positive) of the edges: dict-free (i, j, w) arrays, both directions."""
    ii, jj, ww = [], [], []
    for k in range(3):
        i, j, o = tris[:, k], tris[:, (k + 1) % 3], tris[:, (k + 2) % 3]
        u, v = p[i] - p[o], p[j] - p[o]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        cot = (u * v).sum(1) / np.maximum(cross, 1e-9)
        w = np.clip(0.5 * cot, 0.05, 20.0)
        ii += [i, j]
        jj += [j, i]
        ww += [w, w]
    ii, jj, ww = np.concatenate(ii), np.concatenate(jj), np.concatenate(ww)
    m = coo_matrix((ww, (ii, jj)), shape=(n, n)).tocsr()  # sums the two triangles of an inner edge
    m = m.tocoo()
    return m.row, m.col, m.data


def arap(rest: np.ndarray, tris: np.ndarray, constraints: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
         iterations: int = 25, init: np.ndarray | None = None) -> np.ndarray:
    """As-rigid-as-possible: the vertex positions closest to rigid copies of `rest` around every vertex while
    meeting the soft `constraints` [(vertex ids, weights, target xy, strength)] (a pin = 3 ids + barycentric
    weights; an anchor = 1 id). `rest` and the result in photo px."""
    n = len(rest)
    i, j, w = _cot_weights(rest, tris, n)
    lap = coo_matrix((np.concatenate([-w, np.bincount(i, w, n)]),
                      (np.concatenate([i, np.arange(n)]), np.concatenate([j, np.arange(n)]))), shape=(n, n)).tocsr()
    rows, cols, vals, rhs_w = [], [], [], []
    targets = []
    for ids, wts, target, strength in constraints:
        rows.append(np.full(len(ids), len(targets)))
        cols.append(ids)
        vals.append(wts * np.sqrt(strength))
        targets.append(np.asarray(target, np.float64) * np.sqrt(strength))
    if not targets:
        return rest.copy() if init is None else init.copy()
    c = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(targets), n)).tocsr()
    a = (lap + c.T @ c).tocsc()
    solve = splu(a)
    ct = c.T @ np.asarray(targets)
    e = rest[j] - rest[i]  # rest edge (i -> j), the cells' edges
    # first guess: Laplacian editing with no rotation (rest's own differential coordinates)
    delta = lap @ rest
    p = solve.solve(delta + ct) if init is None else init.copy()
    for _ in range(iterations):
        d = p[j] - p[i]
        cov = np.zeros((n, 2, 2))
        np.add.at(cov, i, w[:, None, None] * e[:, :, None] * d[:, None, :])
        u, _, vt = np.linalg.svd(cov)
        r = np.transpose(vt, (0, 2, 1)) @ np.transpose(u, (0, 2, 1))
        bad = np.linalg.det(r) < 0
        if bad.any():
            u[bad, :, 1] *= -1
            r[bad] = np.transpose(vt[bad], (0, 2, 1)) @ np.transpose(u[bad], (0, 2, 1))
        rot_e = 0.5 * np.einsum("kab,kb->ka", r[i] + r[j], e)
        b = np.zeros((n, 2))
        np.add.at(b, i, -w[:, None] * rot_e)
        p = solve.solve(b + ct)
    return p


def _constraint_pins(layer: Layer, offset: int) -> list:
    """A pin holds its design point (barycentric in a rest triangle) at `dst`, and carries the vertices around it
    along (a small patch, fading out over ~1.2 mesh edges), so it bends the cloth smoothly instead of pinching it
    at one point."""
    mesh = layer.mesh
    rest = mesh.rest_pts()
    base = mesh.base_verts()
    lo, hi = rest.min(0), rest.max(0)
    radius = 1.2 * mesh.density
    out = []
    for pin in layer.pins:
        target = lo + np.asarray(pin.src) * (hi - lo)
        ids, wts = locate_in(rest, mesh.tris(), target)
        dst = np.asarray(pin.dst, np.float64)
        src_base = (base[ids] * wts[:, None]).sum(0)
        out.append((ids + offset, wts, dst, 1000.0))
        d = np.linalg.norm(base - src_base, axis=1)
        for v in np.nonzero(d < 2 * radius)[0]:
            fall = float(np.exp(-(d[v] / radius) ** 2))
            if fall > 0.05:
                out.append((np.array([v + offset]), np.array([1.0]), base[v] + (dst - src_base), 200.0 * fall))
    return out


def solve(t: Template, pieces: list[str] | None = None) -> list[str]:
    """Solve the pins of `pieces` (default every piece with a TriMesh) and of every piece seamed to them, jointly:
    the seam pairs are one unknown each, so they stay identical. Writes each mesh's `points`; returns the solved
    pieces."""
    tri_layers = {layer.piece: layer for layer in t.layers if isinstance(layer.mesh, TriMesh)}
    want = set(pieces or tri_layers) & set(tri_layers)
    links = [s for s in t.seams if s.a in tri_layers and s.b in tri_layers]
    group, changed = set(want), True
    while changed:  # the pieces seamed to them, transitively
        changed = False
        for s in links:
            if (s.a in group) != (s.b in group):
                group |= {s.a, s.b}
                changed = True
    order = [p for p in tri_layers if p in group]
    if not order:
        return []
    offsets, n = {}, 0
    for p in order:
        offsets[p] = n
        n += len(tri_layers[p].mesh.base)
    parent = np.arange(n)  # union-find of the seam pairs

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in links:
        if s.a in offsets and s.b in offsets:
            for ia, ib in s.pairs:
                ra, rb = find(offsets[s.a] + ia), find(offsets[s.b] + ib)
                if ra != rb:
                    parent[rb] = ra
    roots = np.array([find(k) for k in range(n)])
    uniq, idx = np.unique(roots, return_inverse=True)
    m = len(uniq)
    base = np.zeros((m, 2))
    cnt = np.zeros(m)
    tris, cons = [], []
    for p in order:
        layer, off = tri_layers[p], offsets[p]
        b = layer.mesh.base_verts()
        np.add.at(base, idx[off:off + len(b)], b)
        np.add.at(cnt, idx[off:off + len(b)], 1)
        tris.append(idx[layer.mesh.tris() + off])
        for ids, wts, target, strength in _constraint_pins(layer, off):
            cons.append((idx[ids], wts, target, strength))
        if layer.anchorOutline:
            for v in layer.mesh.loop():
                cons.append((np.array([idx[off + v]]), np.array([1.0]), b[v], 5.0))
    base /= np.maximum(cnt, 1)[:, None]
    tris = np.concatenate(tris)
    has_pins = any(tri_layers[p].pins for p in order)
    solved = arap(base, tris, cons) if has_pins else base
    for p in order:
        layer, off = tri_layers[p], offsets[p]
        pts = solved[idx[off:off + len(layer.mesh.base)]]
        layer.mesh.points = [(round(float(x), 3), round(float(y), 3)) for x, y in pts]
    return order


# --- seams ------------------------------------------------------------------------------------------------------------------
def _arc(loop: np.ndarray, pts: np.ndarray, p0, p1) -> np.ndarray:
    """The boundary vertices of `loop` between the ones nearest to `p0` and `p1` (the shorter way round)."""
    i0 = int(np.argmin(np.linalg.norm(pts[loop] - np.asarray(p0), axis=1)))
    i1 = int(np.argmin(np.linalg.norm(pts[loop] - np.asarray(p1), axis=1)))
    n = len(loop)
    fwd = [(i0 + k) % n for k in range((i1 - i0) % n + 1)]
    back = [(i0 - k) % n for k in range((i0 - i1) % n + 1)]
    return loop[fwd if len(fwd) <= len(back) else back]


def link_seam(t: Template, a: str, b: str, tol: float | None = None, between=None) -> SeamLink:
    """Pair the boundary vertices of pieces `a` and `b` that lie within `tol` px (default half the coarser
    density) one to one, nearest first, and move each pair to their midpoint (photo base + points, and rest), so
    the seam is shared. `between` [[x, y], [x, y]]: only the stretch of both outlines between these two photo
    points (the seam's ends), so a sleeve lying along the body is not glued to it. Replaces an earlier link of the
    same two pieces."""
    la, lb = t.layer(a), t.layer(b)
    if not isinstance(la.mesh, TriMesh) or not isinstance(lb.mesh, TriMesh):
        raise ValueError("seams link built meshes: run mesh_build on both pieces first")
    ma, mb = la.mesh, lb.mesh
    tol = tol or 0.5 * max(ma.density, mb.density)
    ba, bb = ma.loop(), mb.loop()
    if between is not None:
        if len(between) != 2:
            raise ValueError("between: the seam's two end points [[x, y], [x, y]]")
        ba = _arc(ba, ma.base_verts(), *between)
        bb = _arc(bb, mb.base_verts(), *between)
    pa, pb = ma.base_verts()[ba], mb.base_verts()[bb]
    d = np.linalg.norm(pa[:, None] - pb[None], axis=-1)
    pairs, used_a, used_b = [], set(), set()
    for k in np.argsort(d, axis=None):
        i, j = np.unravel_index(k, d.shape)
        if d[i, j] > tol:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((int(ba[i]), int(bb[j])))
    if len(pairs) < 2:
        raise ValueError(f"pieces {a} and {b} share no edge within {tol:.1f} px")
    base_a, base_b = [list(v) for v in ma.base], [list(v) for v in mb.base]
    rest_a, rest_b = [list(v) for v in ma.rest], [list(v) for v in mb.rest]
    for ia, ib in pairs:
        mid = [(base_a[ia][k] + base_b[ib][k]) / 2 for k in (0, 1)]
        base_a[ia] = base_b[ib] = mid
        rmid = [(rest_a[ia][k] + rest_b[ib][k]) / 2 for k in (0, 1)]
        rest_a[ia] = rest_b[ib] = rmid
    ma.base, ma.rest = [tuple(v) for v in base_a], [tuple(v) for v in rest_a]
    mb.base, mb.rest = [tuple(v) for v in base_b], [tuple(v) for v in rest_b]
    link = SeamLink(a=a, b=b, pairs=pairs)
    t.seams = [s for s in t.seams if {s.a, s.b} != {a, b}] + [link]
    ma.points, mb.points = ma.base, mb.base
    solve(t, [a, b])
    return link
