"""The cap's print must run smooth (the person: "cảm giác mọi thứ không hề mượt"): the brim laid as a ruled strip
between its seam and its rim (rows follow both edges, not a square's corners), the crown's fit interpolated C1 between
its coarse mesh's vertices (lines bent at every triangle edge)."""
import cv2
import numpy as np

from fullprint import printfile
from fullprint.geometry import build_mesh
from fullprint.layers import NAMES

U_BRIM = [[0, 0], [0, 600], [100, 900], [500, 1000], [900, 900], [1000, 600], [1000, 0], [900, 0], [700, 300],
          [500, 400], [300, 300], [100, 0]]


def _flips(T, mesh):
    tris, P = mesh.tris(), mesh.verts()
    tu, tv = T[tris[:, 1]] - T[tris[:, 0]], T[tris[:, 2]] - T[tris[:, 0]]
    pu, pv = P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]
    r = (tu[:, 0] * tv[:, 1] - tu[:, 1] * tv[:, 0]) / (pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0])
    return int((r * np.sign(np.median(r)) <= 0).sum())


def _brim_photo():
    xs = np.linspace(100, 1100, 60)
    top = np.c_[xs, 140 - 0.00012 * (xs - 600) ** 2]
    bot = np.c_[xs[::-1], 330 + 120 * np.cos((xs[::-1] - 600) / 500 * np.pi / 2)]
    photo = np.r_[top, bot] + np.random.default_rng(1).normal(0, 1.2, (120, 2))  # a raster outline's wobble
    lab = np.zeros((600, 1300), np.uint8)
    cv2.fillPoly(lab, [np.round(photo).astype(np.int32)], NAMES.index("brim") + 1)
    cv2.fillPoly(lab, [np.round(np.r_[top, [[1100, 0], [100, 0]]] - [0, 3]).astype(np.int32)], NAMES.index("crown") + 1)
    return build_mesh(photo.tolist(), 30, 1.0), lab


def test_brim_is_a_ruled_strip_from_its_seam_to_its_rim():
    mesh, lab = _brim_photo()
    T = printfile.ruled_fit(U_BRIM, (0, 0, 1000, 1000), mesh, lab, NAMES.index("brim") + 1, NAMES.index("crown") + 1)
    assert T is not None and _flips(T, mesh) == 0
    P = mesh.verts()
    at = lambda q: T[int(np.argmin(np.hypot(*(P - q).T)))]  # noqa: E731
    # the seam's middle on the U's bottom (the inner edge), the rim's middle on the template's outer bottom: the
    # seam's run along the crown broken by the outline's wobble still taken whole (its longest piece alone laid the
    # brim's middle 200 px off, on the template's side)
    assert np.hypot(*(at([600, 140]) - [500, 400])) < 40
    assert np.hypot(*(at([600, 450]) - [500, 1000])) < 40
    assert "brim" in printfile.RULED_PIECES


def test_crown_map_is_smooth_between_mesh_vertices():
    # a curved fit sampled on a coarse mesh: linear per triangle kinks at every edge, Clough-Tocher follows the curve
    mesh = build_mesh([[0, 0], [800, 0], [800, 600], [0, 600]], 45, 1.0)
    uv = mesh.verts() / 800.0
    f = lambda q: np.c_[q[:, 0] * 1000 + 300 * q[:, 1] ** 2, q[:, 1] * 1000 + 200 * np.sin(q[:, 0] * 3)]  # noqa: E731
    T = f(uv)
    g = np.linspace(0.05, 0.7, 50)
    qq = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    k, bary = printfile._locate(uv, mesh.tris(), qq)
    lin = (bary[..., None] * T[mesh.tris()[k]]).sum(1)
    sm = printfile._smooth_between(T, uv, qq, lin, None)
    e_lin, e_sm = np.abs(lin - f(qq)).max(), np.abs(sm - f(qq)).max()
    assert e_sm < e_lin * 0.5
    assert "crown" in printfile.SMOOTH_MAP_PIECES
