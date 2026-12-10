"""The AOP template: the photo, its garment pieces as layers (drawn by `z`, back to front) and each piece's mesh.

Two kinds of mesh, both a triangle mesh in the end (`verts / rest / uv / tris / boundary`):
- `Mesh` (phase 1, hand-written): `rows` x `cols` nodes, row-major, node (r, c) = piece point (u, v) =
  (c / (cols-1), r / (rows-1)) at `points[r * cols + c]` in photo px; on the flat pattern by `uv` (per node),
  `uvQuad` (bilinear corners) or `uvRect`.
- `TriMesh` (phase 2, `mesh_build`): a triangulation fitted to the piece outline. `base` = the fitted photo
  positions (the ARAP rest shape), `points` = the solved ones (pins bend it), `rest` = the flat piece in pattern
  units (`base / pxPerUnit` when built), `boundary` = the outline's vertex loop.

A piece's `placement` (rotate / scale / offset about its rest centre) puts it on the design canvas, so the
pattern direction of a sleeve can be set; `grain` is the fabric grain (degrees, drawn on the grid preview).
Two pieces sewn together share seam vertices (`Template.seams` pairs, identical photo + rest points): a design
sampled in pattern space runs on across the seam when both placements agree (`seams()` reports the jump).

`LayerMap` is a layer rasterised once: for every photo pixel the mesh covers, its pattern point and piece uv
(barycentric in the triangle under it), plus the layer's alpha. Rendering is then one remap per layer."""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]
PIECE_RE = r"^[A-Za-z][A-Za-z0-9_-]{0,15}$"
CODES = ("F", "B", "L", "R", "collar", "cuff", "hem", "hood", "pocket", "crown", "brim", "brimunder", "other")
SEAM_TOL_PX = 0.75     # two boundary vertices closer than this (photo px) are the same seam vertex
SEAM_TOL_UNITS = 1e-3  # their pattern points must agree within this


class Png(BaseModel):
    model_config = ConfigDict(extra="forbid")
    png: str  # a file of the template (or a source: url / data url / read root), white = inside


class Mesh(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cols: int = Field(ge=2, le=200)
    rows: int = Field(ge=2, le=200)
    points: list[Point]
    uvRect: tuple[float, float, float, float] | None = None
    uvQuad: tuple[Point, Point, Point, Point] | None = None
    uv: list[Point] | None = None

    @model_validator(mode="after")
    def _shape(self):
        n = self.rows * self.cols
        if len(self.points) != n:
            raise ValueError(f"points: need rows*cols = {n} points, got {len(self.points)}")
        if self.uv is not None and len(self.uv) != n:
            raise ValueError(f"uv: need rows*cols = {n} points, got {len(self.uv)}")
        if self.uv is None and self.uvQuad is None and self.uvRect is None:
            raise ValueError("give uv, uvQuad or uvRect (the piece on the flat pattern)")
        return self

    def grid(self) -> np.ndarray:
        """(rows, cols, 2) photo px."""
        return np.asarray(self.points, np.float64).reshape(self.rows, self.cols, 2)

    def piece_uv(self) -> np.ndarray:
        """(rows, cols, 2) piece coordinates 0..1."""
        u, v = np.meshgrid(np.linspace(0, 1, self.cols), np.linspace(0, 1, self.rows))
        return np.stack([u, v], -1)

    def pattern(self) -> np.ndarray:
        """(rows, cols, 2) pattern points of the nodes (before the layer's placement)."""
        if self.uv is not None:
            return np.asarray(self.uv, np.float64).reshape(self.rows, self.cols, 2)
        if self.uvQuad is not None:
            q = np.asarray(self.uvQuad, np.float64)
        else:
            x, y, w, h = self.uvRect
            q = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64)
        uv = self.piece_uv()
        u, v = uv[..., :1], uv[..., 1:]
        return (1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + u * v * q[2] + (1 - u) * v * q[3]

    # the triangle-mesh view
    def verts(self) -> np.ndarray:
        return self.grid().reshape(-1, 2)

    def base_verts(self) -> np.ndarray:
        return self.verts()

    def rest_pts(self) -> np.ndarray:
        return self.pattern().reshape(-1, 2)

    def uvs(self) -> np.ndarray:
        return self.piece_uv().reshape(-1, 2)

    def tris(self) -> np.ndarray:
        return triangles(self.rows, self.cols)

    def loop(self) -> np.ndarray:
        idx = np.arange(self.rows * self.cols).reshape(self.rows, self.cols)
        return np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])


class TriMesh(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["tri"] = "tri"
    base: list[Point]                 # photo px, fitted to the outline (the ARAP rest shape)
    points: list[Point]               # photo px, solved (pins); = base without pins
    rest: list[Point]                 # the flat piece, pattern units
    triangles: list[tuple[int, int, int]]
    boundary: list[int]
    density: float = 24.0

    @model_validator(mode="after")
    def _shape(self):
        n = len(self.base)
        if len(self.points) != n or len(self.rest) != n:
            raise ValueError("base, points and rest: one entry per vertex")
        if not self.triangles:
            raise ValueError("triangles: at least one")
        tris = np.asarray(self.triangles)
        if tris.min() < 0 or tris.max() >= n:
            raise ValueError("triangles: vertex index out of range")
        if self.boundary and (min(self.boundary) < 0 or max(self.boundary) >= n):
            raise ValueError("boundary: vertex index out of range")
        return self

    def verts(self) -> np.ndarray:
        return np.asarray(self.points, np.float64)

    def base_verts(self) -> np.ndarray:
        return np.asarray(self.base, np.float64)

    def rest_pts(self) -> np.ndarray:
        return np.asarray(self.rest, np.float64)

    def uvs(self) -> np.ndarray:
        r = self.rest_pts()
        lo, hi = r.min(0), r.max(0)
        return (r - lo) / np.maximum(hi - lo, 1e-9)

    def tris(self) -> np.ndarray:
        return np.asarray(self.triangles, np.int64)

    def loop(self) -> np.ndarray:
        return np.asarray(self.boundary, np.int64)


def _boundary(mesh) -> np.ndarray:
    return mesh.loop()


def _rest(mesh) -> np.ndarray:
    return mesh.rest_pts()


class Placement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rotate: float = 0.0               # degrees, counter-clockwise on the design canvas
    scale: float = Field(default=1.0, gt=0, le=100)
    offset: Point = (0.0, 0.0)        # pattern units

    def identity(self) -> bool:
        return self.rotate % 360 == 0 and self.scale == 1 and tuple(self.offset) == (0, 0)

    def apply(self, rest: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """The design-canvas points of `rest`: scaled and rotated about `centre`, then offset."""
        if self.identity():
            return rest
        a = math.radians(self.rotate)
        rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])  # y down: ccw on screen
        return centre + (rest - centre) @ rot.T * self.scale + np.asarray(self.offset)


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    src: Point  # piece uv 0..1 (of the flat piece's box)
    dst: Point  # photo px


class Block(BaseModel):
    """A real pattern block of a piece for one size (uploaded SVG / DXF), in template units."""
    model_config = ConfigDict(extra="forbid")
    cut: list[Point]
    notches: list[tuple[Point, Point]] = []
    bleed: float = Field(default=0.0, ge=0, le=20)
    source: str = ""


class PrintGrid(BaseModel):
    """Step 3's fit: the print template piece's lattice (cols x rows cells over its box) laid on the photo - each
    node's photo px, row by row. Dragged until the template sits on the garment; every design follows it."""
    model_config = ConfigDict(extra="forbid")
    kind: str
    cols: int = Field(ge=1, le=80)
    rows: int = Field(ge=1, le=80)
    points: list[Point]
    us: list[float] | None = None  # column fractions 0..1 (cols + 1) when lines were inserted / removed; None = even
    vs: list[float] | None = None  # row fractions (rows + 1)
    # triangle mode (step 3 editor, points added / removed anywhere): each point's template fraction and the
    # triangles over them (they cover the template box); cols x rows is then only the lattice the checks sample
    st: list[Point] | None = None
    tris: list[tuple[int, int, int]] | None = None

    @model_validator(mode="after")
    def _count(self):
        if self.tris is not None:
            if self.st is None or len(self.st) != len(self.points) or len(self.points) < 3 or not self.tris:
                raise ValueError("printGrid: triangle mode needs st (one per point) and tris")
            if any(not 0 <= i < len(self.points) for t in self.tris for i in t):
                raise ValueError("printGrid.tris: a point index out of range")
            return self
        if len(self.points) != (self.cols + 1) * (self.rows + 1):
            raise ValueError(f"printGrid: {(self.cols + 1) * (self.rows + 1)} points for {self.cols}x{self.rows} cells")
        for name, f, n in (("us", self.us, self.cols), ("vs", self.vs, self.rows)):
            if f is None:
                continue
            if len(f) != n + 1 or abs(f[0]) > 1e-6 or abs(f[-1] - 1) > 1e-6 \
                    or any(b - a <= 1e-6 for a, b in zip(f, f[1:])):
                raise ValueError(f"printGrid.{name}: {n + 1} increasing fractions from 0 to 1")
        return self


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    piece: str = Field(pattern=PIECE_RE)
    code: str | None = None           # F / B / L / R / collar / cuff / ... (default: from the piece name)
    printable: bool = True
    z: float | None = None            # draw order (higher in front); None: its place in the list
    mask: list[Point] | Png | None = None  # the outline (photo px polygon) / PNG; None: the mesh's own cover
    mesh: Mesh | TriMesh | None = None
    pins: list[Pin] = []
    anchorOutline: bool = True        # the solve keeps the outline where the mesh was built
    placement: Placement = Placement()
    grain: float = 0.0                # degrees, 0 = the flat piece's vertical
    blocks: dict[str, Block] = {}     # size -> pattern block
    printGrid: PrintGrid | None = None  # step 3: the print template fitted on this piece (None: the machine's fit)
    visibleSpan: tuple[float, float] | None = None  # sleeve: the part of the flat piece the photo shows (lo, hi
    #                                  fractions of its width; 0.5 = its centre line, the arm's outer line); None: default

    @field_validator("visibleSpan")
    @classmethod
    def _span(cls, v):
        if v is not None and not (0 <= v[0] < v[1] <= 1):
            raise ValueError("visibleSpan: 0 <= lo < hi <= 1")
        return v

    @model_validator(mode="after")
    def _needs(self):
        if self.printable and self.mesh is None and self.mask is None:
            raise ValueError(f"layer {self.piece}: a printable layer needs a mesh (or an outline to build one)")
        if self.mesh is None and self.mask is None:
            raise ValueError(f"layer {self.piece}: give a mask or a mesh")
        if isinstance(self.mask, list) and len(self.mask) < 3:
            raise ValueError(f"layer {self.piece}: a mask polygon needs 3+ points")
        return self

    def kind(self) -> str:
        return self.code or (self.piece if self.piece in CODES else self.piece.rstrip("LR0123456789") or "other")

    def rest_centre(self) -> np.ndarray:
        r = _rest(self.mesh)
        return (r.min(0) + r.max(0)) / 2

    def pattern_points(self) -> np.ndarray:
        """(n, 2) design-canvas points of the mesh vertices (rest + placement)."""
        return self.placement.apply(_rest(self.mesh), self.rest_centre())

    def ready(self) -> bool:
        """Printable with a mesh: drawn with the design."""
        return self.printable and self.mesh is not None


class SeamLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: str
    b: str
    pairs: list[tuple[int, int]]  # (vertex of a, vertex of b), identical after linking and every solve


class Template(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    name: str = ""
    image: str
    unit: str = "cm"
    pxPerUnit: float = Field(default=10.0, gt=0, le=1000)  # photo px per pattern unit (a built mesh's rest)
    colorRegionMask: list[Point] | Png | Literal["auto", "layers"] = "layers"
    layers: list[Layer] = []
    shading: str | None = None     # PNG multiply map (255 = 1.0); None: from the photo's luminance
    highlight: str | None = None   # PNG screen map (255 = 1.0); None: none / from the luminance
    shadingRef: float = Field(default=0.9, gt=0, lt=1)  # luminance percentile of the garment taken as 1.0
    shadingStrength: float = Field(default=1.0, ge=0, le=4)  # folds deeper (> 1) or flatter (< 1)
    displacement: float = Field(default=0.0, ge=0, le=20)    # px the print follows the fabric's shading
    edgeFix: bool = True           # decontaminate the silhouette edge (no fringe on dark colours)
    sizes: dict[str, float] = {}   # size -> scale of the pattern pieces against the template's (1.0)
    seams: list[SeamLink] = []
    printKind: str | None = None   # the print template (print-templates/<kind>) its designs are drawn on; None: guessed

    @field_validator("layers")
    @classmethod
    def _unique(cls, layers):
        names = [layer.piece for layer in layers]
        if len(set(names)) != len(names):
            raise ValueError("layers: each piece once")
        return layers

    def layer(self, piece: str) -> Layer:
        for layer in self.layers:
            if layer.piece == piece:
                return layer
        raise KeyError(piece)

    def ordered(self) -> list[Layer]:
        """The layers back to front: by z (None = its index * 10), ties in list order."""
        keyed = [(layer.z if layer.z is not None else i * 10.0, i, layer) for i, layer in enumerate(self.layers)]
        return [layer for *_, layer in sorted(keyed, key=lambda k: (k[0], k[1]))]

    def printable(self) -> list[Layer]:
        return [layer for layer in self.layers if layer.ready()]

    def pattern_bbox(self) -> tuple[float, float, float, float]:
        """x0, y0, x1, y1 of every printable piece on the design canvas."""
        layers = self.printable()
        if not layers:
            raise ValueError("no printable piece with a mesh yet")
        pts = np.concatenate([layer.pattern_points() for layer in layers])
        return (*pts.min(0).tolist(), *pts.max(0).tolist())


# --- seams ------------------------------------------------------------------------------------------------------------------
def seams(t: Template) -> list[dict]:
    """Per pair of printable pieces: the boundary vertices at the same photo point (`shared`), the largest pattern
    jump between them (`jump`, pattern units; 0 = the design runs on) and whether they are linked."""
    out = []
    layers = t.printable()
    edges = {}
    for layer in layers:
        b = _boundary(layer.mesh)
        edges[layer.piece] = (layer.mesh.verts()[b], layer.pattern_points()[b])
    linked = {frozenset((s.a, s.b)): s for s in t.seams}
    for i, a in enumerate(layers):
        ga, pa = edges[a.piece]
        for b in layers[i + 1:]:
            link = linked.get(frozenset((a.piece, b.piece)))
            if link is not None:  # a linked seam: its pairs are the seam
                pairs = np.asarray(link.pairs if link.a == a.piece else [(j, i_) for i_, j in link.pairs])
                va, vb = a.pattern_points()[pairs[:, 0]], b.pattern_points()[pairs[:, 1]]
                jump = float(np.linalg.norm(va - vb, axis=-1).max()) if len(pairs) else 0.0
                out.append({"a": a.piece, "b": b.piece, "shared": int(len(pairs)), "jump": round(jump, 4),
                            "continuous": jump <= SEAM_TOL_UNITS, "linked": True})
                continue
            gb, pb = edges[b.piece]
            d = np.linalg.norm(ga[:, None] - gb[None], axis=-1)
            ia, ib = np.nonzero(d <= SEAM_TOL_PX)
            if len(ia) < 2:
                continue
            jump = float(np.linalg.norm(pa[ia] - pb[ib], axis=-1).max())
            out.append({"a": a.piece, "b": b.piece, "shared": int(len(ia)), "jump": round(jump, 4),
                        "continuous": jump <= SEAM_TOL_UNITS, "linked": False})
    return out


def warnings(t: Template, image_size: tuple[int, int]) -> list[str]:
    w, h = image_size
    out = []
    for layer in t.layers:
        if layer.printable and layer.mesh is None:
            out.append(f"{layer.piece}: printable but no mesh yet (mesh_build)")
    for layer in t.printable():
        g = layer.mesh.verts()
        if (g[:, 0] < -1).any() or (g[:, 0] > w + 1).any() or (g[:, 1] < -1).any() or (g[:, 1] > h + 1).any():
            out.append(f"{layer.piece}: mesh points outside the {w}x{h} photo")
        flipped = folds(g, layer.mesh.tris(), layer.mesh.base_verts() if isinstance(layer.mesh, TriMesh) else None)
        if flipped:
            out.append(f"{layer.piece}: {flipped} mesh triangles fold over (pins too far apart?)")
    for s in seams(t):
        if not s["continuous"]:
            out.append(f"seam {s['a']}-{s['b']}: the pattern jumps {s['jump']} {t.unit} across it")
    return out


def _signed_area(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def folds(p: np.ndarray, tris: np.ndarray, ref: np.ndarray | None = None) -> int:
    """How many triangles are flipped against their orientation in `ref` (else the majority's)."""
    s = _signed_area(p, tris)
    if ref is not None:
        r = _signed_area(ref, tris)
        ok = np.abs(r) > 1e-9
        return int(((np.sign(s) != np.sign(r)) & ok & (np.abs(s) > 1e-9)).sum())
    s = np.sign(s[np.abs(s) > 1e-6])
    return int(min((s > 0).sum(), (s < 0).sum()))


# --- rasterised layers ------------------------------------------------------------------------------------------------------
@dataclass
class LayerMap:
    piece: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive) in photo px
    alpha: np.ndarray               # (h, w) float32 0..1, the layer's mask (cut by the garment region)
    pattern: np.ndarray | None      # (h, w, 2) float32 design-canvas point, NaN outside the mesh
    uv: np.ndarray | None           # (h, w, 2) float32 piece uv

    def paste(self, full: np.ndarray, part: np.ndarray) -> None:
        x0, y0, x1, y1 = self.box
        full[y0:y1, x0:x1] = part


def triangles(rows: int, cols: int) -> np.ndarray:
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    b, d = a + 1, a + cols
    e = d + 1
    return np.concatenate([np.stack([a, b, d], 1), np.stack([b, e, d], 1)])


def rasterise_tris(pts: np.ndarray, attrs: list[np.ndarray], tris: np.ndarray, size: tuple[int, int],
                   pad: int = 2) -> tuple[tuple[int, int, int, int], list[np.ndarray], np.ndarray]:
    """Triangles over an image of `size`: (box, per-attribute (h, w, k) maps barycentric in the triangle under each
    pixel (NaN where none), cover 0/1). Last triangle drawn wins where they overlap (a fold)."""
    w, h = size
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("the mesh is outside the photo")
    local = pts - (x0, y0)
    index = np.full((y1 - y0, x1 - x0), -1, np.int32)
    shift = 4
    fixed = np.rint(local * (1 << shift)).astype(np.int32)
    for k, tri in enumerate(tris):
        cv2.fillConvexPoly(index, fixed[tri], int(k), lineType=cv2.LINE_8, shift=shift)
    ys, xs = np.nonzero(index >= 0)
    t = tris[index[ys, xs]]
    pa, pb, pc = local[t[:, 0]], local[t[:, 1]], local[t[:, 2]]
    px = np.stack([xs, ys], 1).astype(np.float64)
    v0, v1, v2 = pb - pa, pc - pa, px - pa
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    wb = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    wc = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.stack([1 - wb - wc, wb, wc], 1)[..., None]
    maps = []
    for a in attrs:
        m = np.full(index.shape + (a.shape[1],), np.nan, np.float32)
        m[ys, xs] = (bary * a[t]).sum(1)
        maps.append(m)
    return (int(x0), int(y0), int(x1), int(y1)), maps, (index >= 0).astype(np.float32)


def fill_nearest(maps: list[np.ndarray], cover: np.ndarray, want: np.ndarray) -> None:
    """Where `want` but not `cover`: the value of the nearest covered pixel (a mask 1 px past the mesh still
    gets the design, no seam line)."""
    holes = (want > 0) & (cover == 0)
    if not holes.any() or not cover.any():
        return
    src = (cover == 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(cover > 0)
    lut = np.zeros(labels.max() + 1, np.int64)
    lut[labels[ys, xs]] = np.arange(len(ys))
    hy, hx = np.nonzero(holes)
    near = lut[labels[hy, hx]]
    for m in maps:
        m[hy, hx] = m[ys[near], xs[near]]


def rasterise(layer_or_mesh, size: tuple[int, int]):
    """A mesh (or a layer, with its placement) over the photo: (box, pattern, uv, cover)."""
    if isinstance(layer_or_mesh, Layer):
        mesh, pattern = layer_or_mesh.mesh, layer_or_mesh.pattern_points()
    else:
        mesh, pattern = layer_or_mesh, _rest(layer_or_mesh)
    box, (pat, uv), cover = rasterise_tris(mesh.verts(), [pattern, mesh.uvs()], mesh.tris(), size)
    return box, pat, uv, cover


def polygon_mask(points, size: tuple[int, int], aa: bool = True) -> np.ndarray:
    w, h = size
    out = np.zeros((h, w), np.uint8)
    cv2.fillPoly(out, [np.rint(np.asarray(points) * 16).astype(np.int32)], 255,
                 lineType=cv2.LINE_AA if aa else cv2.LINE_8, shift=4)
    return out.astype(np.float32) / 255


def outline(mesh) -> np.ndarray:
    """The mesh's boundary polygon (photo px)."""
    return mesh.verts()[_boundary(mesh)]


def auto_garment(photo: np.ndarray, cover: np.ndarray, max_chroma: float = 14.0, min_lightness: float = 80.0,
                 band: int = 20, scale: float = 0.5) -> np.ndarray:
    """The (white / light) garment of a studio photo by GrabCut, seeded by the layers (`cover` 0/1): deep inside
    them garment, `band` px around their edge unsure, farther out background, skin / hair (chroma) and dark pixels
    background. Kept within 2 px of the layers. 0..1 float. (Phase 1's "auto"; `segment.garment` is the general
    one, for any garment colour.)"""
    h, w = cover.shape
    kernel = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)  # noqa: E731
    cov = (cover > 0).astype(np.uint8)
    seed = np.full((h, w), cv2.GC_BGD, np.uint8)
    seed[cv2.dilate(cov, kernel(band)) > 0] = cv2.GC_PR_BGD
    seed[cov > 0] = cv2.GC_PR_FGD
    seed[cv2.erode(cov, kernel(band)) > 0] = cv2.GC_FGD
    lab = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    seed[(chroma >= max_chroma) | (lab[..., 0] < min_lightness)] = cv2.GC_BGD
    seed[backdrop(lab) & (cov == 0)] = cv2.GC_BGD  # inside a layer a grey fold may be the backdrop's colour
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(seed, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    if (mask == cv2.GC_FGD).any() or (mask == cv2.GC_PR_FGD).any():
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        except cv2.error:  # one colour only: keep the seed
            pass
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel(1)).astype(np.float32)
    fg = cv2.resize(cv2.GaussianBlur(fg, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_LINEAR)
    fg = np.clip((fg - 0.5) * 1.6 + 0.5, 0, 1)  # a smooth edge, not the half-size staircase
    return np.minimum(fg, cv2.dilate(cov, kernel(2)).astype(np.float32))


def backdrop(lab: np.ndarray, tol: float = 8.0) -> np.ndarray:
    """The pixels of the backdrop's colour (the border's median) connected to the image border."""
    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3), lab[:, :4].reshape(-1, 3),
                             lab[:, -4:].reshape(-1, 3)])
    like = (np.linalg.norm(lab - np.median(border, 0), axis=-1) <= tol).astype(np.uint8)
    _, labels = cv2.connectedComponents(like, connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, edge[edge > 0]) & (like > 0)


def load(path: Path) -> Template:
    return Template.model_validate_json(Path(path).read_text())
