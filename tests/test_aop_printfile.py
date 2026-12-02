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
    sleeve = printfile.fit_map(poly, box, uv, tris, "L", grid=33)  # a sleeve: its front half, the middle of the width
    assert abs(sleeve[0, 0, 0] - 1100) < 6 and abs(sleeve[0, -1, 0] - 1300) < 6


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
