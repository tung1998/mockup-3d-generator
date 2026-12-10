"""Print templates: the seam boxes read off a printer's dashed seam drawing, each photo piece's box on the canvas, and
the printFile design (one canvas image, every piece its crop)."""
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from fullprint import printfile
from fullprint.server import create_app
from fullprint.service import Service
from tests.test_aop import data_url, template_json


def dashed(img, p, q, dash=48, gap=24, th=12):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = np.linalg.norm(q - p)
    t = 0.0
    while t < n:
        a, b = p + (q - p) * t / n, p + (q - p) * min(t + dash, n) / n
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, th)
        t += dash + gap


def test_seam_geometry_reads_outline_band_and_collar():
    a = np.zeros((1600, 1400), np.uint8)
    for p, q in [((200, 300), (1200, 300)), ((1200, 300), (1200, 1400)), ((1200, 1400), (200, 1400)),
                 ((200, 1400), (200, 300)), ((200, 1250), (1200, 1250))]:  # the outline + a hem band line
        dashed(a, p, q)
    for p, q in [((500, 80), (900, 80)), ((900, 80), (900, 160)), ((900, 160), (500, 160)), ((500, 160), (500, 80))]:
        dashed(a, p, q)  # the collar strip above
    g = printfile.seam_geometry(a, (1000, 2000))
    x, y, w, h = g["outline"]
    assert abs(x - 1194) < 12 and abs(y - 2294) < 12 and abs(w - 1012) < 24 and abs(h - 1112) < 24
    assert g["band"] and abs(g["band"][1] - 3250) < 12
    assert abs(g["body"][3] - (3250 - 2294)) < 14
    assert g["collar"] and abs(g["collar"][0] - 1494) < 12 and g["collar"][2] > 3 * g["collar"][3]


def spec():
    box = lambda x, y, w, h, band=None, collar=None: {  # noqa: E731
        "box": [x, y, w, h], "outline": [x, y, w, h], "body": [x, y, w, h - (band or 0)],
        "band": [x, y + h - band, w, band] if band else None, "collar": collar, "polygon": []}
    return {"kind": "sweat", "canvas": [1000, 500], "files": [],
            "pieces": {"front": box(250, 100, 200, 300, 40, [300, 50, 100, 20]), "back": box(500, 100, 200, 300, 40),
                       "lsleeve": box(780, 150, 200, 250, 30), "rsleeve": box(20, 150, 200, 250, 30)}}


def test_crops_split_bands_only_when_the_photo_has_them():
    c = printfile.crops(spec(), ["F", "B", "L", "R"])
    assert c["F"] == [250, 100, 200, 300] and c["L"] == [780, 150, 200, 250]
    c = printfile.crops(spec(), ["F", "B", "L", "R", "hem", "cuff", "collar"])
    assert c["F"] == [250, 100, 200, 260] and c["hem"] == [250, 360, 200, 40]
    assert c["L"] == [780, 150, 200, 220] and c["cuff"] == [780, 370, 200, 30]
    assert c["collar"] == [300, 50, 100, 20]
    assert printfile.guess_kind(["F", "B", "hood"]) == "hoodie"
    assert printfile.guess_kind(["F", "cuffL"]) == "sweat" and printfile.guess_kind(["F", "B", "L"]) == "tee"


def test_print_file_design_renders_each_piece_from_its_box(tmp_path):
    root = tmp_path / "aop"
    d = root / "print-templates" / "tee"
    d.mkdir(parents=True)
    s = spec()
    s["kind"], s["files"] = "tee", ["structure.jpg"]
    (d / "spec.json").write_text(json.dumps(s))
    Image.new("RGB", (1000, 500), (200, 200, 200)).save(d / "structure.jpg")
    # a design of the library (the template has none of its own): the front box pure green, the rest red
    canvas = np.zeros((500, 1000, 3), np.uint8)
    canvas[..., 0] = 255
    canvas[100:400, 250:450] = (0, 255, 0)
    svc = Service(root)
    with TestClient(create_app(root), base_url="http://127.0.0.1:8090") as c:
        t = template_json()
        assert c.post("/templates", json=t).status_code == 200
        assert [k["kind"] for k in c.get("/print-templates").json()] == ["tee"]
        info = c.get("/templates/two-piece/print-template").json()
        assert info["kind"] == "tee" and info["crops"]["F"] == [250, 100, 200, 300]
        assert c.patch("/templates/two-piece", json={"printKind": "nope"}).status_code == 422
        assert c.patch("/templates/two-piece", json={"printKind": "tee"}).status_code == 200
        assert c.post("/print-designs", json={"kind": "tee", "image": data_url(Image.new("RGB", (40, 40)))}).status_code == 422
        d = c.post("/print-designs", json={"kind": "tee", "name": "xanh", "image": data_url(Image.fromarray(canvas))}).json()
        assert [x["name"] for x in c.get("/print-designs?kind=tee").json()] == ["xanh"]
        assert c.get("/print-designs?kind=sweat").json() == []
        assert c.get(f"/print-designs/{d['id']}/image?small=1").status_code == 200
        r = c.post("/render", json={"templateId": "two-piece", "design": {"mode": "printFile",
                                                                          "image": f"print-design:{d['id']}"}})
        assert r.status_code == 200, r.text
        img = np.asarray(Image.open(__import__("io").BytesIO(r.content)).convert("RGB")).astype(int)
        body = img[40:90, 80:120]  # inside the F piece
        assert body[..., 1].mean() > 150 and body[..., 0].mean() < 90
        # a design of another shape: the client's crops (fractions) are used as given
        r = c.post("/render", json={"templateId": "two-piece", "design": {
            "mode": "printFile", "image": data_url(Image.new("RGB", (40, 40), (0, 0, 255))), "crops": {"F": [0, 0, 1, 1]}}})
        img = np.asarray(Image.open(__import__("io").BytesIO(r.content)).convert("RGB")).astype(int)
        assert img[40:90, 80:120, 2].mean() > 150
        assert c.get("/print-templates/tee/files/spec.json").status_code == 404
        # the template's own picture (step "Ghép template"), crops worked out by the server
        r = c.post("/render", json={"templateId": "two-piece", "design": {"mode": "printFile",
                                                                          "image": "print-template:tee/structure.jpg"}})
        assert r.status_code == 200, r.text
        assert [x["printKind"] for x in c.get("/templates").json()] == ["tee"]
        # step 3's grid: the machine's, then one saved (the render follows it), then dropped
        g = c.get("/templates/two-piece/print-grid/F?cols=2&rows=2").json()
        assert g["kind"] == "tee" and not g["saved"] and len(g["points"]) == 9 and g["crop"] == [250, 100, 200, 300]
        pts = [[x + 5, y] for x, y in g["points"]]
        assert c.put("/templates/two-piece/print-grid/F", json={"cols": 2, "rows": 2, "points": pts[:4]}).status_code == 422
        assert c.put("/templates/two-piece/print-grid/F", json={"cols": 2, "rows": 2, "points": pts}).status_code == 200
        assert c.get("/templates/two-piece/print-grid/F").json()["saved"]
        assert c.post("/render", json={"templateId": "two-piece", "version": "draft", "design": {
            "mode": "printFile", "image": "print-template:tee/structure.jpg"}}).status_code == 200
        assert c.put("/templates/two-piece/print-grid/F", json={"reset": True}).status_code == 200
        assert not c.get("/templates/two-piece/print-grid/F").json()["saved"]
        assert c.get("/templates/two-piece/print-grid/nope").status_code == 404
        assert c.delete(f"/print-designs/{d['id']}").status_code == 200 and c.get("/print-designs").json() == []
        assert c.get("/print-designs/../spec/image").status_code == 404
    svc.close()


def test_fit_map_lays_the_seam_outline_along_the_piece():
    # a flat piece narrowing to its bottom (a trapezoid in uv) and a straight template piece: each row's ends meet
    uv = np.array([[0, 0], [1, 0], [0.75, 1], [0.25, 1]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    box = [1000, 2000, 400, 800]
    poly = [[1000, 2000], [1400, 2000], [1400, 2800], [1000, 2800]]
    m = printfile.fit_map(poly, box, uv, tris, "F", grid=33)
    bottom = m[-1]  # the last row: the piece spans 0.25..0.75 of its box, the template all of it
    x_at = lambda u: np.interp(u, np.linspace(0, 1, 33), bottom[:, 0])  # noqa: E731
    assert abs(x_at(0.25) - 1000) < 12 and abs(x_at(0.75) - 1400) < 12 and abs(x_at(0.5) - 1200) < 6
    top = m[0]
    assert abs(top[0, 0] - 1000) < 6 and abs(top[-1, 0] - 1400) < 6
    assert np.allclose(m[:, 0, 1], np.linspace(2000, 2800, 33), atol=1)  # down: unchanged
    sleeve = printfile.fit_map(poly, box, uv, tris, "L", grid=33)  # a left sleeve, front view: its left half
    assert abs(sleeve[0, 0, 0] - 1000) < 6 and abs(sleeve[0, -1, 0] - 1200) < 6
    side = printfile.fit_map(poly, box, uv, tris, "L", grid=33, vis=printfile.sleeve_span("L", 1))  # side-on: middle
    assert abs(side[0, 0, 0] - 1100) < 6 and abs(side[0, -1, 0] - 1300) < 6


def test_fit_grid_round_trips_the_machine_fit_and_follows_a_drag():
    # a straight piece: uv -> photo is x*100+50, y*200+20; the template box is the piece's uv (no outline)
    from fullprint.template import TriMesh
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    mesh = TriMesh(base=[(50, 20), (150, 20), (150, 220), (50, 220)], points=[(50, 20), (150, 20), (150, 220), (50, 220)],
                   rest=[tuple(p) for p in uv], triangles=[(0, 1, 2), (0, 2, 3)], boundary=[0, 1, 2, 3])
    g = printfile.auto_grid(None, [0, 0, 10, 10], mesh, "collar", 2, 2)
    assert np.allclose(g[4], [100, 120]) and np.allclose(g[0], [50, 20]) and np.allclose(g[8], [150, 220])
    st = printfile.grid_map(g, 2, 2, mesh, grid=5)
    assert np.allclose(st, np.stack(np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5)), -1), atol=1e-6)
    # the grid shifted 10 px right on the photo: each piece point now takes the template from 0.1 of the box left
    st = printfile.grid_map(g + (10, 0), 2, 2, mesh, grid=5)
    assert np.allclose(st[2, 2], [0.4, 0.5], atol=1e-6)


def test_band_grid_follows_a_curved_strip():
    """A collar-like arc: the lattice runs along it, top row on the free (inner) edge for a collar, sewn row on the
    side touching the rest of the garment."""
    import cv2
    import numpy as np

    from fullprint import printfile as pf

    h, w = 400, 600
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (300, 50), (220, 220), 0, 20, 160, 1, 40)  # a U-shaped band (thick 40 px)
    body = np.zeros((h, w), np.uint8)
    cv2.ellipse(body, (300, 50), (300, 300), 0, 0, 180, 1, -1)
    body[mask > 0] = 0
    cv2.ellipse(body, (300, 50), (200, 200), 0, 0, 180, 0, -1)  # only outside the band's outer arc
    g = pf.band_grid(mask, body, 12, 2, attach="bottom").reshape(3, 13, 2)
    r = np.hypot(g[..., 0] - 300, g[..., 1] - 50)
    assert g[0, 0, 0] < g[0, -1, 0]                     # left to right
    assert r[0].mean() < r[-1].mean()                   # top row inner (free) edge, bottom row outer (sewn)
    assert np.all(np.abs(r[1, 1:-1] - 220) < 6)         # the middle row runs along the band's middle (round caps aside)


def test_design_from_one_image_per_piece(tmp_path):
    """POST /print-designs {pieces}: each image covers its piece's box (ribs on top); replacing keeps the rest."""
    import io

    root = tmp_path / "aop"
    d = root / "print-templates" / "sweat"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec()))
    with TestClient(create_app(root), base_url="http://127.0.0.1:8090") as c:
        slots = c.get("/print-templates/sweat/design-slots").json()["slots"]
        assert {"front", "back", "front.band", "front.collar", "lsleeve.band"} <= set(slots)
        red, blue = data_url(Image.new("RGB", (30, 60), (255, 0, 0))), data_url(Image.new("RGB", (50, 10), (0, 0, 255)))
        assert c.post("/print-designs", json={"kind": "sweat", "pieces": {"nope": red}}).status_code == 422
        a = c.post("/print-designs", json={"kind": "sweat", "name": "a", "pieces": {"front": red, "front.band": blue}}).json()
        assert a["pieces"] == ["front", "front.band"]
        assert c.get(f"/print-designs/{a['id']}/pieces/front").status_code == 200
        img = np.asarray(Image.open(io.BytesIO(c.get(f"/print-designs/{a['id']}/image").content)).convert("RGB")).astype(int)
        assert abs(img[200, 350] - (255, 0, 0)).max() < 40      # the front box: red
        assert abs(img[380, 350] - (0, 0, 255)).max() < 40      # its hem band: blue over it
        assert img[200, 600].min() > 215                       # the back: no image, white
        b = c.post("/print-designs", json={"kind": "sweat", "name": "b", "replaces": a["id"],
                                          "pieces": {"back": red, "front.band": None}}).json()
        assert b["id"] != a["id"] and b["pieces"] == ["back", "front"]
        assert [x["id"] for x in c.get("/print-designs?kind=sweat").json()] == [b["id"]]
        img = np.asarray(Image.open(io.BytesIO(c.get(f"/print-designs/{b['id']}/image").content)).convert("RGB")).astype(int)
        assert img[380, 350].min() > 215                       # the dropped hem band is blank, not the front under it


def test_place_image_moves_scales_and_rotates():
    """A piece image laid in its box: default cover-fit; offset / scale / rotation as `place` says; white outside."""
    from fullprint.printfile import place_image

    im = Image.new("RGB", (100, 100), (255, 0, 0))
    im.paste((0, 0, 255), (0, 0, 50, 100))  # left half blue
    a = np.asarray(place_image(im, 200, 100)).astype(int)  # cover: 200 wide, top / bottom cropped
    assert abs(a[50, 20] - (0, 0, 255)).max() < 30 and abs(a[50, 180] - (255, 0, 0)).max() < 30
    b = np.asarray(place_image(im, 200, 100, {"x": 0.5, "s": 0.5})).astype(int)  # half size, centre moved right
    assert b[50, 20].min() > 240                            # the left is empty now: white
    assert abs(b[50, 170] - (0, 0, 255)).max() < 30           # spans 150..250: its blue left half shows
    c = np.asarray(place_image(im, 100, 100, {"r": 180})).astype(int)  # turned over: blue on the right
    assert abs(c[50, 80] - (0, 0, 255)).max() < 30 and abs(c[50, 20] - (255, 0, 0)).max() < 30
    d = np.asarray(place_image(im, 100, 100, {"r": 90})).astype(int)  # clockwise: the left half goes to the top
    assert abs(d[20, 50] - (0, 0, 255)).max() < 30 and abs(d[80, 50] - (255, 0, 0)).max() < 30


def test_harmonic_sleeve_fit_lays_armhole_and_cuff_on_their_seams_without_folds():
    # a straight sleeve piece (photo x 100..200, y 0..400): the body (F) along its left side at the top, the cuff
    # under it; the template sleeve is a box. The harmonic fit lays the piece's cuff side on the template's bottom,
    # the shoulder tip on the top, and folds nowhere
    from fullprint.layers import NAMES
    from fullprint.template import TriMesh
    xs, ys = np.linspace(100, 200, 6), np.linspace(0, 400, 21)
    pts = [(float(x), float(y)) for y in ys for x in xs]
    nx = len(xs)
    tris = []
    for r in range(len(ys) - 1):
        for c in range(nx - 1):
            i = r * nx + c
            tris += [(i, i + 1, i + nx + 1), (i, i + nx + 1, i + nx)]
    rest = [((x - 100) / 100, y / 400) for x, y in pts]
    mesh = TriMesh(base=pts, points=pts, rest=rest, triangles=tris, boundary=[])
    lab = np.zeros((420, 300), np.int32)
    lab[0:400, 100:201] = NAMES.index("R") + 1
    lab[0:400, 60:100] = NAMES.index("F") + 1
    lab[400:420, 100:201] = NAMES.index("cuff") + 1
    poly = [(0, 0), (1000, 0), (1000, 2000), (0, 2000)]
    T = printfile.harmonic_fit(poly, [0, 0, 1000, 2000], mesh, "R", vis=(0.5, 1.0), labels=lab)
    P, tr = mesh.verts(), mesh.tris()
    d1, d2 = T[tr[:, 1]] - T[tr[:, 0]], T[tr[:, 2]] - T[tr[:, 0]]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    assert (area * np.sign(np.median(area)) >= -1e-3).all()  # none turned over (a corner's sliver may lie flat)
    bottom = [i for i, (x, y) in enumerate(pts) if y == 400]
    assert np.allclose(T[bottom, 1], 2000, atol=15)
    assert T[:, 0].min() >= 495 and T[:, 0].max() <= 1005  # the visible half only


def test_piece_files_cut_the_templates_pieces_from_the_design():
    from PIL import Image
    spec = {"canvas": [1000, 500], "pieces": {"front": {"outline": [100, 50, 400, 400], "body": [100, 50, 400, 350],
            "band": [100, 400, 400, 50], "collar": [200, 40, 200, 20], "box": [100, 50, 400, 400],
            "polygon": [(100, 50), (500, 50), (500, 450), (300, 450)]}}}
    img = Image.new("RGB", (500, 250), (10, 200, 30))  # half the canvas size
    files = {p: (im, box) for p, im, box in printfile.piece_files(spec, img, ["F", "hem"])}
    im, box = files["F"]
    assert box == [100, 50, 400, 350] and im.size == (200, 175)
    a = np.asarray(im)[..., 3]
    assert a[5, 195] == 255 and a[170, 3] == 0  # inside / outside the cut line (the slanted left side)
    assert np.asarray(files["hem"][0])[..., 3].min() == 255  # a band: its whole box


def test_harmonic_tee_sleeve_finds_its_opening_without_a_cuff():
    # as above with no cuff under the piece: the opening is the run between the two corners far from the armhole
    from fullprint.layers import NAMES
    from fullprint.template import TriMesh
    xs, ys = np.linspace(0, 1, 6), np.linspace(0, 200, 11)
    # a tee-like sleeve: the outer side slants out towards the opening, so the shoulder corner is blunt
    pts = [(float(100 + u * (40 + 60 * y / 200 + 60 * (y / 200) ** 4)), float(y)) for y in ys for u in xs]
    nx = len(xs)
    tris = []
    for r in range(len(ys) - 1):
        for c in range(nx - 1):
            i = r * nx + c
            tris += [(i, i + 1, i + nx + 1), (i, i + nx + 1, i + nx)]
    mesh = TriMesh(base=pts, points=pts, rest=[(u, y / 200) for y in ys for u in xs], triangles=tris, boundary=[])
    lab = np.zeros((220, 300), np.int32)
    lab[0:201, 100:261] = NAMES.index("R") + 1
    lab[0:100, 60:100] = NAMES.index("F") + 1  # the armhole: the upper half of the left side
    loop = printfile._boundary_loop(mesh.tris())
    xy = mesh.verts()[loop]
    arm, cuff = printfile._photo_parts(xy, lab, NAMES.index("R") + 1, [NAMES.index("F") + 1], [NAMES.index("cuff") + 1])
    assert arm and not cuff
    op = printfile._opening(xy, printfile._trim_armhole(xy, arm, 1.0))
    ids = (op[0] + np.arange(op[1])) % len(loop)
    assert (xy[ids, 1] >= 180).all() and (xy[ids, 1] == 200).mean() > 0.6  # the bottom edge (a corner px off)
    T = printfile.harmonic_fit([(0, 0), (1000, 0), (1000, 1000), (0, 1000)], [0, 0, 1000, 1000], mesh, "R",
                               vis=(0.5, 1.0), labels=lab)
    bottom = [i for i, (x, y) in enumerate(pts) if y == 200]
    assert np.allclose(T[bottom, 1], 1000, atol=15)


def test_pocket_fit_lays_its_outline_on_the_templates_without_folds():
    # a kangaroo pocket in the photo (a trapezoid, narrow top) onto the template's pocket outline (a trapezoid too):
    # every edge vertex lands on the template's outline, corners on corners, nothing folds
    from fullprint.template import TriMesh
    xs, ys = np.linspace(0, 1, 9), np.linspace(0, 1, 7)
    pts = [(float(100 + 60 * (1 - y) + u * (300 - 120 * (1 - y))), float(500 + 200 * y)) for y in ys for u in xs]
    nx = len(xs)
    tris = []
    for r in range(len(ys) - 1):
        for c in range(nx - 1):
            i = r * nx + c
            tris += [(i, i + 1, i + nx + 1), (i, i + nx + 1, i + nx)]
    mesh = TriMesh(base=pts, points=pts, rest=[(u, y) for y in ys for u in xs], triangles=tris, boundary=[])
    poly = [(1200, 0), (1800, 0), (2000, 600), (2000, 800), (1000, 800), (1000, 600)]
    box = [1000, 0, 1000, 800]
    assert "pocket" in printfile.HARMONIC and printfile.FIT_PART["pocket"] == "pocket"
    T = printfile.harmonic_fit(poly, box, mesh, "pocket")
    assert T is not None
    P = np.asarray(pts)
    tl = int(np.argmin(P[:, 0] + P[:, 1]))
    br = int(np.argmax(P[:, 0] + P[:, 1]))
    assert np.allclose(T[tl], (1200, 0), atol=25) and np.allclose(T[br], (2000, 800), atol=25)
    bottom = [i for i, (x, y) in enumerate(pts) if y == 700]
    assert np.allclose(T[bottom, 1], 800, atol=8)
    a, b, c = T[np.asarray(tris)[:, 0]], T[np.asarray(tris)[:, 1]], T[np.asarray(tris)[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    assert (np.sign(area) == np.sign(np.median(area))).all()


def test_boundary_loop_passes_through_a_pinch_vertex():
    import numpy as np
    from fullprint import printfile
    # two squares (two triangles each) touching at vertex 2: the outline runs through it twice
    tris = np.array([[0, 1, 2], [0, 2, 3], [2, 4, 5], [2, 5, 6]])
    loop = printfile._boundary_loop(tris)
    assert sorted(set(loop.tolist())) == [0, 1, 2, 3, 4, 5, 6]
    assert len(loop) == 8


def test_bend_fit_moves_inside_keeps_edge_and_never_folds():
    import numpy as np
    from fullprint import printfile

    class M:  # a 21 x 21 square mesh, photo px = template px
        def __init__(self):
            xs, ys = np.meshgrid(np.linspace(0, 400, 21), np.linspace(0, 400, 21))
            self.v = np.c_[xs.ravel(), ys.ravel()]
            t = []
            for r in range(20):
                for c in range(20):
                    a = r * 21 + c
                    t += [[a, a + 1, a + 22], [a, a + 22, a + 21]]
            self.t = np.array(t)

        def verts(self):
            return self.v

        def tris(self):
            return self.t
    m = M()
    T = m.verts().copy()
    # the square at template (200, 200) was read 60 px higher: far more than the gap to the edge allows unfolded
    out = printfile.bend_fit(T, m, [[[200, 200], [200, 140]], [[200, 300], [200, 280]], [[100, 200], [100, 190]]])
    loop = printfile._boundary_loop(m.tris())
    assert np.allclose(out[loop], T[loop])  # the edge (seams) stays
    centre = int(np.argmin(np.hypot(*(m.verts() - (200, 140)).T)))
    assert out[centre][1] > 150  # pulled toward the read place: the template point there is now lower
    a, b, c = out[m.t[:, 0]], out[m.t[:, 1]], out[m.t[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    assert (area > 0).all()
