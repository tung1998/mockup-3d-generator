"""The seam graph of a panel map, for an agent: the same "Lưới viền" the pixel editor's N tool shows (static/pixels.html,
buildGraph / chainPts / gApply), so a seam can be moved as a line with points instead of painted px.

The graph runs on pixel CORNERS: a point (x, y) is the corner between px (x-1, y-1), (x, y-1), (x-1, y) and (x, y), so a
seam at x = 500 lies between px 499 and 500. A chain is the border between two labels from node to node; a node is a
corner where the border forks (3+ labels meet) or ends. Chains with "none" on one side are the garment's outline: it
starts from step 1 (the white garment) and the first split, and moves like any seam. A seam end on the outline (a
"slide" node: exactly two outline chains meet there) slides along the outline unless moved with free=True.
Between two points that have not moved, a chain keeps its exact px path: one moved point changes only the border
next to it.

Moving a line: the px between its old path and its new line take the label of the line's side; px of a third piece
never change; then a lone px with four neighbours of another label takes theirs."""
from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fullprint.layers import NAMES

# point density per level (as the editor's "Điểm" select): a point each time the direction turned TURN degrees or the
# path ran LMAX px, plus what RDP needs to stay within EPS px; none closer than LMIN
LEVELS = [{"turn": 24, "lmax": 120, "eps": 2.5, "lmin": 6}, {"turn": 12, "lmax": 60, "eps": 1.2, "lmin": 4},
          {"turn": 7, "lmax": 35, "eps": 0.8, "lmin": 3}, {"turn": 4, "lmax": 20, "eps": 0.5, "lmin": 2}]
LEVEL_NAMES = {"few": 0, "medium": 1, "many": 2, "most": 3}
STEP = ((1, 0), (-1, 0), (0, 1), (0, -1))  # right, left, down, up


class GraphError(ValueError):
    pass


def level_of(level) -> int:
    if isinstance(level, str) and level in LEVEL_NAMES:
        return LEVEL_NAMES[level]
    try:
        i = int(level)
    except (TypeError, ValueError):
        raise GraphError(f"level: 0-3 or one of {list(LEVEL_NAMES)}")
    if not 0 <= i < len(LEVELS):
        raise GraphError(f"level: 0-3 or one of {list(LEVEL_NAMES)}")
    return i


def version(lab: np.ndarray, level: int) -> str:
    """Names this graph: an edit naming another version is refused (the map changed since the agent looked)."""
    return hashlib.sha1(np.ascontiguousarray(lab, np.uint8).tobytes() + bytes([level])).hexdigest()[:12]


def name(v: int) -> str:
    return "none" if v == 0 else NAMES[v - 1]


# --- building ---------------------------------------------------------------------------------------------------------------
def rdp(P: list, eps: float) -> list:
    if len(P) < 3:
        return list(P)
    keep = [False] * len(P)
    keep[0] = keep[-1] = True
    st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        (ax, ay), (bx, by) = P[i], P[j]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy) or 1.0
        m, md = -1, eps
        for k in range(i + 1, j):
            d = abs(dy * (P[k][0] - ax) - dx * (P[k][1] - ay)) / L
            if d > md:
                md, m = d, k
        if m > 0:
            keep[m] = True
            st += [(i, m), (m, j)]
    return [q for q, k in zip(P, keep) if k]


def chain_pts(raw: list, level: int = 1) -> list:
    """The draggable points along a border path (its two end nodes not included): denser where it bends. A slant is
    a px staircase whose direction swings at every step, so this works on the path averaged over +-SM px, compares
    the direction with the one at the last point (no summing of swings) and puts the points on the averaged path;
    each keeps its raw index (an untouched span keeps its exact px)."""
    L, n = LEVELS[level], len(raw)
    if n < 3:
        return []
    SM, W = 4, 6
    R = np.asarray(raw, np.float64)
    sm = R.copy()
    for i in range(1, n - 1):
        r = min(SM, i, n - 1 - i)
        sm[i] = R[i - r:i + r + 1].mean(0)
    keep = np.zeros(n, bool)
    st = [(0, n - 1)]
    while st:  # RDP on the averaged path, by index
        i, j = st.pop()
        if j - i < 2:
            continue
        a, b = sm[i], sm[j]
        d = b - a
        l = math.hypot(*d) or 1.0
        dist = np.abs(d[1] * (sm[i + 1:j, 0] - a[0]) - d[0] * (sm[i + 1:j, 1] - a[1])) / l
        k = int(np.argmax(dist))
        if dist[k] > L["eps"]:
            m = i + 1 + k
            keep[m] = True
            st += [(i, m), (m, j)]

    def dirn(i):
        p, q = sm[max(0, i - W)], sm[min(n - 1, i + W)]
        return math.atan2(q[1] - p[1], q[0] - p[0])

    ref, run = dirn(0), 0.0
    pick = [False] * n
    for i in range(1, n - 1):
        da = dirn(i) - ref
        da = abs(math.atan2(math.sin(da), math.cos(da))) * 180 / math.pi
        run += math.hypot(raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1])
        if da >= L["turn"] or run >= L["lmax"] or keep[i]:
            pick[i] = True
            ref, run = dirn(i), 0.0
    out, last = [], raw[0]
    for i in range(1, n - 1):
        if not pick[i]:
            continue
        q = sm[i]
        if math.hypot(q[0] - last[0], q[1] - last[1]) < L["lmin"]:
            continue
        if math.hypot(q[0] - raw[-1][0], q[1] - raw[-1][1]) < L["lmin"]:
            break
        out.append([float(q[0]), float(q[1]), i, False])  # x, y (on the averaged path), index in raw, straight after
        last = q
    return out



class Graph:
    """nodes [[x, y]] (corner coordinates), chains [{a, b, n0, n1, raw, pts, out}], mode per node: free | slide.
    a = the label on the chain's left (positive cross) side, b = its right."""

    def __init__(self, lab: np.ndarray, level: int = 1):
        self.lab = np.ascontiguousarray(lab).astype(np.uint8).copy()
        self.level = level
        self._build()

    def _build(self):
        lab = self.lab
        H, W = lab.shape
        P = np.zeros((H + 2, W + 2), np.int16)
        P[1:-1, 1:-1] = lab
        # hE[y, x]: edge (x, y)-(x+1, y), px above vs below; vE[y, x]: edge (x, y)-(x, y+1), px left vs right
        hE = P[0:H + 1, 1:W + 1] != P[1:H + 2, 1:W + 1]
        vE = P[1:H + 1, 0:W + 1] != P[1:H + 1, 1:W + 2]
        deg = np.zeros((H + 1, W + 1), np.int8)
        deg[:, :W] += hE
        deg[:, 1:] += hE
        deg[:H, :] += vE
        deg[1:, :] += vE
        hE, vE = hE.copy(), vE.copy()

        def L(x, y):
            return 0 if (x < 0 or y < 0 or x >= W or y >= H) else int(lab[y, x])

        def inc(x, y):
            o = []
            if x < W and hE[y, x]:
                o.append((0, hE, y, x))
            if x > 0 and hE[y, x - 1]:
                o.append((1, hE, y, x - 1))
            if y < H and vE[y, x]:
                o.append((2, vE, y, x))
            if y > 0 and vE[y - 1, x]:
                o.append((3, vE, y - 1, x))
            return o

        def sides(d, x, y):
            if d == 0:
                return L(x, y), L(x, y - 1)
            if d == 1:
                return L(x - 1, y - 1), L(x - 1, y)
            if d == 2:
                return L(x - 1, y), L(x, y)
            return L(x, y - 1), L(x - 1, y - 1)

        node = {}
        nodes = []
        ys, xs = np.nonzero((deg > 0) & (deg != 2))
        for y, x in zip(ys.tolist(), xs.tolist()):
            node[(x, y)] = len(nodes)
            nodes.append([x, y])
        chains = []

        def walk(x, y, e):
            raw = [[x, y]]
            a, b = sides(e[0], x, y)
            while True:
                e[1][e[2], e[3]] = False
                x += STEP[e[0]][0]
                y += STEP[e[0]][1]
                raw.append([x, y])
                if (x, y) in node:
                    break
                nx = inc(x, y)
                if not nx:
                    break
                e = nx[0]
            return {"a": a, "b": b, "n0": node[tuple(raw[0])], "n1": node.get((x, y), node[tuple(raw[0])]), "raw": raw}

        for n in range(len(nodes)):
            x, y = nodes[n]
            while True:
                e = inc(x, y)
                if not e:
                    break
                chains.append(walk(x, y, e[0]))
        # closed borders with no junction (a piece inside another): start anywhere on them
        left = np.argwhere(np.pad(hE, ((0, 0), (0, 1))) | np.pad(vE, ((0, 1), (0, 0))))
        for y, x in left.tolist():
            e = inc(x, y)
            if e:
                node[(x, y)] = len(nodes)
                nodes.append([x, y])
                chains.append(walk(x, y, e[0]))
        for c in chains:
            c["out"] = c["a"] == 0 or c["b"] == 0
            c["pts"] = chain_pts(c["raw"], self.level)
            c["cut0"] = False
        n_out = [[] for _ in nodes]
        for ci, c in enumerate(chains):
            if c["out"]:
                n_out[c["n0"]].append(ci)
                if c["n1"] != c["n0"]:
                    n_out[c["n1"]].append(ci)
        mode = []
        for i in range(len(nodes)):
            if not n_out[i]:
                mode.append("free")
            elif len(n_out[i]) == 2 and all(chains[ci]["n0"] != chains[ci]["n1"] for ci in n_out[i]) \
                    and any(not c["out"] and i in (c["n0"], c["n1"]) for c in chains):
                mode.append("slide")
            else:
                mode.append("free")
        self.nodes, self.chains, self.n_out, self.mode = [[float(x), float(y)] for x, y in nodes], chains, n_out, mode
        # ids: the seams between pieces first, then the outline chains
        self.seams = [ci for ci, c in enumerate(chains) if not c["out"]] + [ci for ci, c in enumerate(chains) if c["out"]]

    # --- reading ------------------------------------------------------------------------------------------------------------
    def poly(self, ci: int) -> list:
        c = self.chains[ci]
        return [self.nodes[c["n0"]][:2], *(q[:2] for q in c["pts"]), self.nodes[c["n1"]][:2]]

    def ends(self, ci: int) -> list:
        """[x, y, k, cut, corner] for the chain's start node, its points, its end node (the ends act as corners)."""
        c = self.chains[ci]
        r, a, b = c["raw"], self.nodes[c["n0"]], self.nodes[c["n1"]]
        n = len(r)

        def pt(q):
            q = list(q) + [None, False, False][len(q) - 2:] if len(q) < 5 else list(q)
            return q[:5]
        return [[a[0], a[1], 0 if (a[0] == r[0][0] and a[1] == r[0][1]) else None, c.get("cut0", False), True],
                *[pt(q) for q in c["pts"]],
                [b[0], b[1], n - 1 if (b[0] == r[-1][0] and b[1] == r[-1][1]) else None, False, True]]

    def path(self, ci: int) -> tuple[list, list]:
        """The chain's new path: the old px path between two unmoved points (nothing deleted between), elsewhere a
        smooth curve through the points (straight next to corner points); and each point's index in it."""
        c = self.chains[ci]
        r, P = c["raw"], self.ends(ci)
        path, at = [[float(P[0][0]), float(P[0][1])]], [0]
        for j in range(1, len(P)):
            p, q = P[j - 1], P[j]
            if p[2] is not None and q[2] is not None and q[2] > p[2] and not p[3]:
                path += [[float(v[0]), float(v[1])] for v in r[p[2] + 1:q[2] + 1]]
            else:
                path += _curve(P, j)
            at.append(len(path) - 1)
        return path, at

    def shape(self, ci: int) -> list:
        """The line drawn for a chain: the smooth curve through its points (the px under it are its raster, a staircase
        on any slant); a speck with no points as its px path."""
        c = self.chains[ci]
        if not c["pts"] and c["n0"] == c["n1"]:
            return c["raw"]
        P = [[q[0], q[1], None, True, q[4]] for q in self.ends(ci)]
        out = [[float(P[0][0]), float(P[0][1])]]
        for j in range(1, len(P)):
            out += _curve(P, j)
        return out

    def seam(self, sid) -> int:
        try:
            sid = int(sid)
            return self.seams[sid]
        except (TypeError, ValueError, IndexError):
            raise GraphError(f"seam: 0-{len(self.seams) - 1} (the ids seam_graph shows; outline lines too)")

    def describe(self, box=None, outline: bool = True) -> dict:
        """The lines (id = index into self.seams: seams between pieces, then outline chains) with their pieces, end
        nodes and points; nodes with their mode."""
        seams, used = [], set()
        for sid, ci in enumerate(self.seams):
            c = self.chains[ci]
            if c["out"] and not outline:
                continue
            P = self.poly(ci)
            if box is not None:
                x0, y0, x1, y1 = box
                if not any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in c["raw"]):
                    continue
            used |= {c["n0"], c["n1"]}
            seams.append({"id": sid, "outline": c["out"], "left": name(c["a"]), "right": name(c["b"]),
                          "n0": c["n0"], "n1": c["n1"],
                          "points": [[round(p[0], 1), round(p[1], 1)] for p in c["pts"]],
                          "corners": [k for k, p in enumerate(c["pts"]) if len(p) > 4 and p[4]],
                          "length_px": len(c["raw"]) - 1, "ends": [[round(v, 1) for v in P[0]], [round(v, 1) for v in P[-1]]]})
        nodes = [{"id": i, "xy": [round(v, 1) for v in self.nodes[i]], "mode": self.mode[i]} for i in sorted(used)]
        return {"seams": seams, "nodes": nodes, "level": self.level,
                "counts": {"seams": sum(not c["out"] for c in self.chains), "outline": sum(c["out"] for c in self.chains),
                           "points": sum(len(c["pts"]) for c in self.chains)}}

    # --- moving -------------------------------------------------------------------------------------------------------------
    def _apply(self, ci: int, new_p: list, slide: dict | None, changed: np.ndarray, bbox: list):
        c = self.chains[ci]
        tail, mid = [], []
        if slide and not c["out"]:
            k, k0, path = slide["k"], slide["k0"], slide["path"]
            seg = path[k0:k + 1] if k >= k0 else path[k:k0 + 1][::-1]
            if c["n1"] == slide["i"]:
                mid = seg
            if c["n0"] == slide["i"] and c["n1"] != slide["i"]:
                tail = seg[::-1]
        poly = np.array(c["raw"] + mid + new_p[::-1] + tail, np.float64)
        H, W = self.lab.shape
        bx = max(0, int(math.floor(poly[:, 0].min())) - 1)
        by = max(0, int(math.floor(poly[:, 1].min())) - 1)
        ex = min(W, int(math.ceil(poly[:, 0].max())) + 1)
        ey = min(H, int(math.ceil(poly[:, 1].max())) + 1)
        if ex > bx and ey > by:
            inside = _even_odd(poly, bx, by, ex, ey)
            yy, xx = np.nonzero(inside)
            yy, xx = yy + by, xx + bx
            cur = self.lab[yy, xx]
            sel = (cur == c["a"]) | (cur == c["b"])  # a third piece stays
            yy, xx, cur = yy[sel], xx[sel], cur[sel]
            if len(yy):
                s = _side(np.array(new_p, np.float64), xx + 0.5, yy + 0.5)
                v = np.where(s > 0, c["a"], c["b"]).astype(np.uint8)
                mv = v != cur
                self.lab[yy[mv], xx[mv]] = v[mv]
                changed[yy[mv], xx[mv]] = True
            bbox[0], bbox[1] = min(bbox[0], bx), min(bbox[1], by)
            bbox[2], bbox[3] = max(bbox[2], ex), max(bbox[3], ey)
        c["raw"] = [[float(q[0]), float(q[1])] for q in new_p]

    def _commit(self, cis: list, slide: dict | None = None, everywhere: bool = False) -> np.ndarray:
        H, W = self.lab.shape
        changed = np.zeros((H, W), bool)
        bbox = [W, H, 0, 0]
        for ci in cis:
            path, at = self.path(ci)
            self._apply(ci, path, slide, changed, bbox)
            c = self.chains[ci]
            c["pts"] = [[q[0], q[1], at[j + 1], False, len(q) > 4 and bool(q[4])] for j, q in enumerate(c["pts"])]
            c["cut0"] = False
        if changed.any() or everywhere:  # a lone px left by the line's rounding (4 neighbours another label) takes theirs
            near = np.ones((H, W), bool) if everywhere else \
                cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            near[0], near[-1], near[:, 0], near[:, -1] = False, False, False, False
            L = self.lab
            lone = np.zeros((H, W), bool)  # a quick pre-pass; each candidate is checked again in order below
            lone[1:-1, 1:-1] = (L[:-2, 1:-1] != L[1:-1, 1:-1]) & (L[:-2, 1:-1] == L[2:, 1:-1]) \
                & (L[:-2, 1:-1] == L[1:-1, :-2]) & (L[:-2, 1:-1] == L[1:-1, 2:])
            for y, x in np.argwhere(near & lone):
                u = self.lab[y - 1, x]
                if u != self.lab[y, x] and u == self.lab[y + 1, x] and u == self.lab[y, x - 1] and u == self.lab[y, x + 1]:
                    self.lab[y, x] = u
                    changed[y, x] = True
        return changed

    def _chains_of(self, i: int) -> list:
        return [ci for ci, c in enumerate(self.chains) if c["n0"] == i or c["n1"] == i]

    def _slide_path(self, i: int) -> dict:
        c1, c2 = (self.chains[ci] for ci in self.n_out[i])
        p1 = c1["raw"] if c1["n1"] == i else c1["raw"][::-1]
        p2 = c2["raw"] if c2["n0"] == i else c2["raw"][::-1]
        return {"i": i, "c1": c1, "c2": c2, "path": [list(map(float, q)) for q in p1 + p2[1:]], "k0": len(p1) - 1}

    def move_point(self, sid, i, to) -> np.ndarray:
        ci = self.seam(sid)
        pts = self.chains[ci]["pts"]
        i = _index(i, len(pts), "i")
        pts[i] = _moved(pts[i], to)
        return self._commit([ci])

    def insert_point(self, sid, at, to=None) -> np.ndarray:
        """A new point on the seam's line nearest `at` (then moved to `to`, if given). On an unchanged px path it
        keeps its place there, so the spans either side stay exact."""
        ci = self.seam(sid)
        c = self.chains[ci]
        P, idx = self.path(ci)
        a = _xy(at)
        best, k = math.inf, 0
        for j in range(len(P) - 1):
            d = _seg_dist(a, P[j], P[j + 1])[0]
            if d < best:
                best, k = d, j
        j = 0
        while j + 1 < len(idx) and idx[j + 1] <= k:
            j += 1
        q = _seg_dist(a, P[k], P[k + 1])[1]
        v = P[k] if math.dist(q, P[k]) <= math.dist(q, P[k + 1]) else P[k + 1]
        E = self.ends(ci)
        new = [q[0], q[1], None, False, False]
        if E[j][2] is not None and E[j + 1][2] is not None and not E[j][3]:
            for m in range(E[j][2] + 1, E[j + 1][2]):
                if c["raw"][m][0] == v[0] and c["raw"][m][1] == v[1]:
                    new = [float(v[0]), float(v[1]), m, False, False]
                    break
        c["pts"].insert(j, new)
        if to is None:
            return np.zeros(self.lab.shape, bool)
        c["pts"][j] = _moved(new, to)
        return self._commit([ci])

    def set_corner(self, sid, i, on: bool = True) -> np.ndarray:
        """Point i a corner (straight spans either side) or a smooth point (the curve runs through it)."""
        ci = self.seam(sid)
        pts = self.chains[ci]["pts"]
        i = _index(i, len(pts), "i")
        q = _moved(pts[i], pts[i][:2])
        q[4] = bool(on)
        pts[i] = q
        return self._commit([ci])

    def smooth(self, sids=None) -> np.ndarray:
        """Lines (ids, or all) as smooth curves through their points: the px staircase goes. Lone px anywhere (all
        four neighbours another label) take their neighbours' label when every line is smoothed."""
        cis = list(self.seams) if sids in (None, "all") else [self.seam(v) for v in (sids if isinstance(sids, list) else [sids])]
        for ci in cis:
            c = self.chains[ci]
            if not c["pts"] and c["n0"] == c["n1"]:
                continue  # a speck: the lone-px pass takes it
            c["pts"] = [_moved(q, q[:2]) for q in c["pts"]]
            c["cut0"] = True
        return self._commit(cis, everywhere=sids in (None, "all"))

    def delete_point(self, sid, i) -> np.ndarray:
        ci = self.seam(sid)
        pts = self.chains[ci]["pts"]
        i = _index(i, len(pts), "i")
        del pts[i]
        if i:
            q = pts[i - 1]
            pts[i - 1] = [q[0], q[1], q[2] if len(q) > 2 else None, True, len(q) > 4 and bool(q[4])]  # the span over the deleted point becomes straight
        else:
            self.chains[ci]["cut0"] = True
        return self._commit([ci])

    def set_points(self, sid, points) -> np.ndarray:
        """The seam's whole line between its two end nodes."""
        ci = self.seam(sid)
        if not isinstance(points, list):
            raise GraphError("points: [[x, y], ...] between the seam's two ends")
        self.chains[ci]["pts"] = [_xy(p) for p in points]
        return self._commit([ci])

    def move_node(self, i, to, free: bool = False) -> np.ndarray:
        """A node to `to` (every line touching it follows, the outline too); a slide node (a seam's end on the
        outline) to the nearest outline corner along the outline, never past its next node - unless free."""
        i = _index(i, len(self.nodes), "node")
        to = _xy(to)
        if self.mode[i] == "free" or free:
            self.nodes[i] = to
            return self._commit(self._chains_of(i))
        d = self._slide_path(i)
        P = d["path"]
        k, bd = d["k0"], math.inf
        for j in range(1, len(P) - 1):
            e = (P[j][0] - to[0]) ** 2 + (P[j][1] - to[1]) ** 2
            if e < bd:
                bd, k = e, j
        d["k"] = k
        self.nodes[i] = list(P[k])
        changed = self._commit([ci for ci in self._chains_of(i) if not self.chains[ci]["out"]], d)
        a, b = P[:k + 1], P[k:]  # the two outline chains split at the node's new place (outline px unchanged)
        d["c1"]["raw"] = a if d["c1"]["n1"] == i else a[::-1]
        d["c2"]["raw"] = b if d["c2"]["n0"] == i else b[::-1]
        for c in (d["c1"], d["c2"]):  # its points again, on the exact path
            c["pts"], c["cut0"] = chain_pts(c["raw"], self.level), False
        return changed

    def run(self, ops: list) -> tuple[np.ndarray, list]:
        """ops in order: {seam, i, to} move a point | {seam, insert: [x, y], to?} add one | {seam, delete: i} |
        {seam, corner: i, on?} a corner / smooth point | {seam, smooth: true} or {smooth: "all" | [ids]} curves |
        {seam, points: [[x, y], ...]} the whole line | {node, to, free?} move an end / junction. `seam` = any line id
        (outline too). Returns (lab, per-op px)."""
        if not isinstance(ops, list) or not ops:
            raise GraphError("ops: [{seam, i, to} | {seam, insert, to?} | {seam, delete} | {seam, points} | {node, to}]")
        done = []
        for o in ops:
            if not isinstance(o, dict):
                raise GraphError("each op is an object")
            if "smooth" in o and "seam" not in o:
                ch = self.smooth(o["smooth"] if o["smooth"] not in (True, "all") else None)
            elif "seam" in o and o.get("smooth"):
                ch = self.smooth([o["seam"]])
            elif "node" in o:
                ch = self.move_node(o["node"], o.get("to"), bool(o.get("free", False)))
            elif "seam" not in o:
                raise GraphError(f"op without seam / node: {o}")
            elif "insert" in o:
                ch = self.insert_point(o["seam"], o["insert"], o.get("to"))
            elif "delete" in o:
                ch = self.delete_point(o["seam"], o["delete"])
            elif "corner" in o:
                ch = self.set_corner(o["seam"], o["corner"], bool(o.get("on", True)))
            elif "points" in o:
                ch = self.set_points(o["seam"], o["points"])
            elif "i" in o and "to" in o:
                ch = self.move_point(o["seam"], o["i"], o["to"])
            else:
                raise GraphError(f"op not understood: {o}")
            done.append(int(ch.sum()))
        return self.lab, done


# --- geometry ---------------------------------------------------------------------------------------------------------------
def _xy(p) -> list:
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise GraphError(f"a point is [x, y] photo px (corner coordinates), not {p!r}")
    return [x, y]


def _moved(q, to) -> list:
    """A point moved (or re-shaped): off its raw path, its corner flag kept."""
    x, y = _xy(to)
    return [x, y, None, False, len(q) > 4 and bool(q[4])]


def _curve(P: list, j: int) -> list:
    """The span P[j-1] -> P[j] as a Hermite curve sampled ~1 px apart (P[j-1] not included): tangents from the
    neighbours scaled by the span lengths; at a corner (q[4]) the tangent runs along the span (two corners: a line)."""
    p1, p2 = P[j - 1], P[j]
    p0 = p1 if (p1[4] or j < 2) else P[j - 2]
    p3 = p2 if (p2[4] or j + 1 >= len(P)) else P[j + 1]
    d12, d01, d23 = math.dist(p1[:2], p2[:2]), math.dist(p0[:2], p1[:2]), math.dist(p2[:2], p3[:2])
    m1 = [(p2[i] - p0[i]) * d12 / (d01 + d12) if d01 + d12 else 0.0 for i in (0, 1)]
    m2 = [(p3[i] - p1[i]) * d12 / (d12 + d23) if d12 + d23 else 0.0 for i in (0, 1)]
    n = max(1, math.ceil(d12))
    out = []
    for s in range(1, n + 1):
        t = s / n
        t2, t3 = t * t, t * t * t
        h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
        out.append([h00 * p1[i] + h10 * m1[i] + h01 * p2[i] + h11 * m2[i] for i in (0, 1)])
    return out


def _index(i, n: int, what: str) -> int:
    try:
        i = int(i)
    except (TypeError, ValueError):
        raise GraphError(f"{what}: an index")
    if not 0 <= i < n:
        raise GraphError(f"{what}: 0-{n - 1}")
    return i


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy or 1e-9
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    q = [a[0] + t * dx, a[1] + t * dy]
    return math.hypot(p[0] - q[0], p[1] - q[1]), q, t


def _side(P: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """+ where (x, y) is on the polyline's left (a) side: the cross sign of the nearest segment."""
    out = np.ones(len(x))
    A, B = P[:-1], P[1:]
    D = B - A
    l2 = np.maximum((D ** 2).sum(1), 1e-9)
    for s in range(0, len(x), 4096):
        px, py = x[s:s + 4096, None], y[s:s + 4096, None]
        t = np.clip(((px - A[:, 0]) * D[:, 0] + (py - A[:, 1]) * D[:, 1]) / l2, 0, 1)
        qx, qy = A[:, 0] + t * D[:, 0], A[:, 1] + t * D[:, 1]
        k = np.argmin((px - qx) ** 2 + (py - qy) ** 2, axis=1)
        out[s:s + 4096] = D[k, 0] * (py[:, 0] - A[k, 1]) - D[k, 1] * (px[:, 0] - A[k, 0])
    return out


def _even_odd(poly: np.ndarray, bx: int, by: int, ex: int, ey: int) -> np.ndarray:
    """Px of [bx, ex) x [by, ey) whose centre lies inside the polygon (even-odd rule)."""
    out = np.zeros((ey - by, ex - bx), bool)
    A, B = poly, np.roll(poly, -1, axis=0)
    xs = np.arange(bx, ex) + 0.5
    for y in range(by, ey):
        cy = y + 0.5
        sel = (A[:, 1] > cy) != (B[:, 1] > cy)
        if not sel.any():
            continue
        a, b = A[sel], B[sel]
        cx = a[:, 0] + (cy - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        out[y - by] = ((xs[:, None] > cx[None, :]).sum(1) % 2) == 1
    return out


# --- drawing ----------------------------------------------------------------------------------------------------------------
SEAM_COLOURS = [(255, 60, 60), (40, 200, 255), (255, 200, 0), (180, 90, 255), (60, 230, 90), (255, 120, 200),
                (255, 150, 40), (0, 160, 160)]


def draw(img: Image.Image, info: dict, g: Graph, ruler: int, labels: bool = True) -> Image.Image:
    """The seams over a pixels.view image: each seam a coloured line with its id, its points numbered (when the view is
    zoomed enough), the outline white; slide nodes as green diamonds, other nodes orange circles."""
    x0, y0 = info["box"][:2]
    sc = info["scale"]
    d = ImageDraw.Draw(img)
    from fullprint.pixels import _font
    f, fs = _font(13), _font(10)

    def P(p):
        return ruler + (p[0] - x0) * sc, ruler + (p[1] - y0) * sc

    shown = {s["id"] for s in info["graph"]["seams"]}
    for sid, ci in enumerate(g.seams):
        if sid not in shown:
            continue
        col = (255, 255, 255) if g.chains[ci]["out"] else SEAM_COLOURS[sid % len(SEAM_COLOURS)]
        pts = [P(p) for p in g.poly(ci)]
        d.line([P(p) for p in g.shape(ci)], fill=col, width=2)
        for k, q in enumerate(pts[1:-1]):
            d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=col, outline=(0, 0, 0))
            if labels and sc >= 1.5:
                d.text((q[0] + 4, q[1] - 12), str(k), fill=col, font=fs, stroke_width=2, stroke_fill=(0, 0, 0))
        m = pts[len(pts) // 2]
        d.text((m[0] + 6, m[1] + 4), f"S{sid}", fill=col, font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    for n in info["graph"]["nodes"]:
        x, y = P(n["xy"])
        if n["mode"] == "slide":
            d.polygon([(x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)], fill=(40, 220, 90), outline=(0, 0, 0))
        else:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 150, 0) if n["mode"] == "free" else (150, 150, 150),
                      outline=(0, 0, 0))
        d.text((x + 7, y + 3), f"N{n['id']}", fill=(255, 255, 255), font=fs, stroke_width=2, stroke_fill=(0, 0, 0))
    return img
