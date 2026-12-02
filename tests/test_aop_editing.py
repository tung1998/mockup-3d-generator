"""AOP phases 2-3 (fullprint): outline snap, fitted meshes, ARAP pins, seam links, segmentation, shading for a
coloured garment, z occlusion, edge decontamination, pattern blocks (SVG / DXF), publish / versions, the editing
REST routes, batch, the editor page and the MCP editing tools. A synthetic photo: grey backdrop, a red garment
(body + a sleeve to its left), a skin-coloured hand on the body."""
import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fullprint import blocks, geometry, segment
from fullprint.server import create_app
from fullprint.template import Layer, Pin, Template, TriMesh, folds

BG, RED, SKIN = (200, 200, 202), (150, 40, 38), (225, 172, 140)
BODY = [[80, 40], [200, 40], [200, 220], [80, 220]]
SLEEVE = [[30, 40], [80, 40], [80, 160], [30, 160]]
HEADERS = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-06-18"}


def photo() -> Image.Image:
    a = np.zeros((260, 240, 3), np.uint8)
    a[:] = BG
    a[40:221, 80:201] = RED
    a[40:161, 30:81] = RED
    a[120:140, 90:190] = (110, 28, 26)   # a fold, darker
    a[60:70, 90:190] = (190, 60, 55)     # a lit ridge, lighter
    a[150:185, 120:160] = SKIN           # a hand on the body
    return Image.fromarray(a)


def data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def stripes(w: int = 64) -> Image.Image:
    a = np.zeros((w, w, 4), np.uint8)
    a[..., 3] = 255
    a[:, : w // 2, 0] = 255
    a[:, w // 2:, 2] = 255
    return Image.fromarray(a)


# --- geometry ---------------------------------------------------------------------------------------------------------------
def test_build_mesh_fits_the_outline():
    m = geometry.build_mesh(BODY, 20, 10.0)
    v, tris = m.verts(), m.tris()
    assert len(v) > 40 and folds(v, tris) == 0
    assert v[:, 0].min() == pytest.approx(80) and v[:, 0].max() == pytest.approx(200)
    loop = v[m.loop()]
    assert len(loop) >= 2 * (120 + 180) / 20 - 2  # the outline sampled every ~20 px
    assert np.allclose(m.rest_pts(), v / 10.0)    # rest = photo px / pxPerUnit
    cent = v[tris].mean(1)
    assert ((cent[:, 0] > 80) & (cent[:, 0] < 200) & (cent[:, 1] > 40) & (cent[:, 1] < 220)).all()


def test_snap_moves_a_rough_outline_onto_the_edges():
    edges = geometry.edge_map(np.asarray(photo()))
    rough = [[86, 46], [194, 34], [205, 226], [74, 214]]  # 4-6 px off
    snapped = np.asarray(geometry.snap(rough, edges, radius=10))
    xs, ys = snapped[:, 0], snapped[:, 1]
    assert abs(np.median(xs[xs > 150]) - 200) <= 2.5 and abs(np.median(xs[xs < 120]) - 80) <= 6


def test_arap_pins_bend_inside_and_keep_the_outline():
    t = Template(image="x.png", layers=[Layer(piece="F", mask=[tuple(p) for p in BODY],
                                               mesh=geometry.build_mesh(BODY, 20, 10.0))])
    layer = t.layer("F")
    layer.pins = [Pin(src=(0.5, 0.5), dst=(150, 150))]  # the centre (140, 130) pulled 10 px right, 20 down
    geometry.solve(t)
    m = layer.mesh
    p, base = m.verts(), m.base_verts()
    centre = np.argmin(np.linalg.norm(base - (140, 130), axis=1))
    assert np.linalg.norm(p[centre] - base[centre] - (10, 20)) < 6
    loop = m.loop()
    assert np.abs(p[loop] - base[loop]).max() < 3  # the outline anchored
    assert folds(p, m.tris(), base) == 0


def test_seam_link_shares_vertices_and_solves_jointly():
    t = Template(image="x.png", layers=[
        Layer(piece="F", mask=[tuple(p) for p in BODY], mesh=geometry.build_mesh(BODY, 20, 10.0)),
        Layer(piece="L", mask=[tuple(p) for p in SLEEVE], mesh=geometry.build_mesh(SLEEVE, 20, 10.0))])
    link = geometry.link_seam(t, "F", "L", between=[[80, 40], [80, 160]])
    assert len(link.pairs) >= 6
    ys = [t.layer("F").mesh.base_verts()[a][1] for a, _ in link.pairs]
    assert min(ys) >= 38 and max(ys) <= 162  # only the stretch between the two ends
    t.layer("L").pins = [Pin(src=(0.6, 0.5), dst=(66, 110))]
    geometry.solve(t, ["L"])
    f, sl = t.layer("F").mesh.verts(), t.layer("L").mesh.verts()
    for a, b in link.pairs:
        assert np.allclose(f[a], sl[b])
    from fullprint.template import seams
    (s,) = [s for s in seams(t) if s["linked"]]
    assert s["jump"] == 0 and s["continuous"]


# --- segmentation / shading -------------------------------------------------------------------------------------------------
def test_segment_keeps_a_red_garment_and_drops_the_hand():
    g = segment.garment(np.asarray(photo()))
    assert g[100, 150] > 0.9 and g[100, 50] > 0.9   # body and sleeve (red is not skin)
    assert g[10, 10] < 0.1                          # backdrop
    assert g[167, 140] < 0.1                        # the hand, though enclosed by the garment


def test_skin_not_cloth_keeps_shaded_cloth_beside_an_arm():
    from fullprint.layers import skin_not_cloth
    rgb = np.zeros((120, 120, 3), np.uint8)
    rgb[:, :40] = (180, 120, 90)      # the arm
    rgb[:, 40:50] = (200, 185, 170)   # white cloth in the arm's shade, warm cast (a global skin rule took it)
    rgb[:, 50:] = (236, 236, 233)     # the cloth in light
    sk = np.zeros((120, 120), bool)
    sk[:, :50] = True                 # what the global rule said
    cloth = np.zeros((120, 120), bool)
    cloth[:, 50:] = True
    out = skin_not_cloth(rgb, sk, cloth, sigma=8)
    assert out[60, 10] and out[60, 37]          # the arm stays skin
    assert not out[60, 42] and not out[60, 48]  # the shaded strip is cloth
    far = np.zeros_like(cloth)                  # no cloth nearby: the rule's answer stays
    assert skin_not_cloth(rgb, sk, far, sigma=8)[60, 45]


def test_shading_for_a_coloured_garment():
    rgb = np.asarray(photo())
    g = segment.garment(rgb)
    shadow, highlight, info = segment.shading(rgb, g)
    assert info["base_rgb"] == list(RED)
    fold, flat, ridge = shadow[130, 150], shadow[100, 150], shadow[65, 150]
    assert fold < 0.65 and fold < flat < ridge and ridge == pytest.approx(1, abs=0.02)  # the lit ridge is the base
    assert highlight[65, 150] > 0.1 and highlight[100, 150] < highlight[65, 150]


# --- blocks -----------------------------------------------------------------------------------------------------------------
SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="10cm" height="20cm" viewBox="0 0 100 200">
<g transform="translate(0,0)"><path d="M 0 0 L 100 0 L 100 200 Q 50 220 0 200 Z"/></g>
<line x1="50" y1="0" x2="50" y2="5"/></svg>"""


def test_svg_block_in_cm_with_a_notch():
    b = blocks.parse(SVG, "svg", None, "cm")
    cut = np.asarray(b["cut"])
    assert cut[:, 0].max() == pytest.approx(10) and cut[:, 1].max() > 20  # the curved hem below 20 cm
    assert b["notches"] == [[[5.0, 0.0], [5.0, 0.5]]]


def test_dxf_block_chains_lines_and_reads_units():
    lines = [((0, 0), (300, 0)), ((300, 0), (300, 400)), ((300, 400), (0, 400)), ((0, 400), (0, 0)),
             ((150, 0), (150, 8))]
    out = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", "4", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for (a, b) in lines:
        out += ["0", "LINE", "10", str(a[0]), "20", str(a[1]), "11", str(b[0]), "21", str(b[1])]
    out += ["0", "ENDSEC", "0", "EOF"]
    b = blocks.parse("\n".join(out), "dxf", None, "cm")
    cut = np.asarray(b["cut"])
    assert np.ptp(cut[:, 0]) == pytest.approx(30) and np.ptp(cut[:, 1]) == pytest.approx(40)
    assert len(b["notches"]) == 1
    with pytest.raises(blocks.BlockError):
        blocks.parse("<svg xmlns='http://www.w3.org/2000/svg'><line x1='0' y1='0' x2='1' y2='1'/></svg>", "svg",
                     None, "cm")


# --- the service over REST --------------------------------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "aop"), base_url="http://127.0.0.1:8090") as c:
        yield c


def ok(r):
    assert r.status_code == 200, r.text
    return r.json()


def build(client):
    ok(client.post("/templates", json={"imageUrl": data_url(photo()), "id": "syn"}))
    seg = ok(client.post("/templates/syn/segment", json={}))
    assert seg["garment_px"] > 25000
    ok(client.post("/templates/syn/pieces", json={"piece": "F", "code": "F", "z": 10, "polygon": BODY,
                                                   "density": 16}))
    ok(client.post("/templates/syn/pieces", json={"piece": "L", "code": "L", "z": 20, "polygon": SLEEVE,
                                                   "density": 16}))
    r = ok(client.post("/templates/syn/seams", json={"a": "F", "b": "L", "between": [[80, 40], [80, 160]]}))
    assert r["seam"]["pairs"] >= 6
    ok(client.post("/templates/syn/shading", json={}))
    return r


def test_editing_flow_publish_and_versions(client):
    build(client)
    loc = ok(client.get("/templates/syn/locate", params={"x": 140, "y": 100}))
    assert loc["piece"] == "F" and 0 < loc["uv"][0] < 1
    r = ok(client.put("/templates/syn/pieces/F/pins", json={"pins": [{"src": loc["uv"], "dst": [146, 112]}]}))
    assert r["solved"] == ["F", "L"] and r["warnings"] == []
    assert [s for s in r["seams"] if s["linked"]][0]["jump"] == 0
    ok(client.put("/templates/syn/pieces/L/placement", json={"rotate": 90, "grain": 90}))
    t = ok(client.get("/templates/syn"))
    assert t["layers"][1]["placement"]["rotate"] == 90 and t["layers"][0]["pins"][0]["dst"] == [146, 112]
    # no published version yet: renders use the draft
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 4}
    r = client.post("/render", json={"templateId": "syn", "design": design})
    assert r.status_code == 200 and r.headers["x-template-version"] == "draft"
    pub = ok(client.post("/templates/syn/publish", json={"note": "first"}))
    assert pub["version"] == 1
    r = client.post("/render", json={"templateId": "syn", "design": design, "color": "#000000"})
    assert r.headers["x-template-version"] == "1"
    before = r.content
    ok(client.delete("/templates/syn/pieces/L"))  # edits change the draft only
    after = client.post("/render", json={"templateId": "syn", "design": design, "color": "#000000"}).content
    assert after == before
    draft = client.post("/render", json={"templateId": "syn", "design": design, "color": "#000000",
                                         "version": "draft"})
    assert draft.content != before
    assert client.post("/render", json={"templateId": "syn", "design": design, "version": 7}).status_code == 404
    assert ok(client.get("/templates"))[0]["published"] == 1


def test_z_order_occlusion(client):
    build(client)
    ok(client.post("/templates/syn/pieces", json={"piece": "R", "code": "R", "z": 30, "snap": False,
                                                   "polygon": [[60, 90], [190, 90], [190, 115], [60, 115]],
                                                   "density": 12}))
    reds = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    blues = Image.new("RGBA", (8, 8), (0, 0, 255, 255))
    design = {"mode": "perPiece", "pieces": {"F": data_url(blues), "R": data_url(reds)}}
    img = np.asarray(Image.open(io.BytesIO(client.post("/render", json={"templateId": "syn", "design": design,
                                                                          "version": "draft"}).content)))
    assert img[100, 150, 0] > img[100, 150, 2]  # the arm (z 30) in front of the body
    assert img[60, 150, 2] > img[60, 150, 0]    # the body elsewhere
    ok(client.patch("/templates/syn/pieces/R", json={"z": 5}))
    img = np.asarray(Image.open(io.BytesIO(client.post("/render", json={"templateId": "syn", "design": design,
                                                                          "version": "draft"}).content)))
    assert img[100, 150, 2] > img[100, 150, 0]  # now behind the body
    masks = client.get("/templates/syn/preview", params={"overlay": "masks"})
    assert masks.status_code == 200


def test_no_fringe_on_dark_colours(client):
    build(client)
    r = client.post("/render", json={"templateId": "syn", "version": "draft", "color": "#000000",
                                     "design": {"mode": "perPiece", "pieces": {
                                         "F": data_url(Image.new("RGBA", (4, 4), (0, 0, 0, 255)))}}})
    img = np.asarray(Image.open(io.BytesIO(r.content))).astype(int)
    lum = img.mean(-1)
    # across the body's right edge (x = 200): black inside, backdrop outside, nothing lighter than the backdrop
    row = lum[100, 190:212]
    assert row.max() <= np.mean(BG) + 4 and row[:5].max() < 40


def test_blocks_and_print_files(client, tmp_path):
    build(client)
    ok(client.patch("/templates/syn", json={"sizes": {"M": 1.0, "L": 1.1}}))
    r = ok(client.put("/templates/syn/pieces/F/blocks/M", json={"svg": SVG, "bleed": 1.0}))
    assert r["block"]["notches"] == 1 and r["block"]["width"] == 10
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 4}
    job = ok(client.post("/print-files", json={"templateId": "syn", "version": "draft", "design": design,
                                               "size": "M", "dpi": 25.4}))
    assert job["status"] == "done", job
    files = {f["piece"]: f for f in job["result"]["files"]}
    assert files["F"]["shape"] == "block" and files["F"]["cutline"] == "F-M-cutline.svg"
    assert files["F"]["width"] == 121  # 10 cm + 2 x 1 cm bleed at 10 px/cm, +1
    assert files["L"]["shape"].startswith("mesh-outline (fallback")
    svg = client.get(f"/jobs/{job['id']}/files/F-M-cutline.svg")
    assert svg.status_code == 200 and "<polygon" in svg.text and "<line" in svg.text
    job = ok(client.post("/print-files", json={"templateId": "syn", "version": "draft", "design": design,
                                               "size": "L", "dpi": 25.4}))
    assert all(f["shape"].startswith("mesh-outline") for f in job["result"]["files"])


def test_refusals_and_batch(client):
    build(client)
    assert client.post("/templates/syn/pieces", json={"piece": "F", "polygon": BODY}).status_code == 409
    assert client.patch("/templates/syn/pieces/nope", json={"z": 1}).status_code == 404
    assert client.put("/templates/syn/pieces/F/pins", json={"pins": [{"src": [3, 3], "dst": [1, 1]}]}).status_code == 422
    assert client.post("/templates/syn/seams", json={"a": "F", "b": "L", "between": [[0, 0], [1, 1]],
                                                     "tol": 0.01}).status_code == 422
    assert client.patch("/templates/syn", json={"image": "x"}).status_code == 422
    assert client.post("/templates/syn/publish").status_code == 200
    r = ok(client.post("/batch", json={"calls": [
        {"op": "piece_placement_set", "args": {"template_id": "syn", "piece": "L", "rotate": 45}},
        {"op": "mesh_build", "args": {"template_id": "syn", "piece": "F", "density": 30}},
        {"op": "nope", "args": {}},
        {"op": "template_publish", "args": {"template_id": "syn"}}]}))
    assert [x["ok"] for x in r] == [True, True, False]  # stops at the first failure
    assert r[1]["result"]["seams_dropped"] == ["F-L"]


def test_editor_page_is_served(client):
    r = client.get("/editor")
    assert r.status_code == 200 and "AOP template editor" in r.text


def rpc(client, method, params=None):
    r = client.post("/mcp", headers=HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": method,
                                                   "params": params or {}})
    assert r.status_code == 200, r.text
    return r.json()["result"]


def test_mcp_pins_and_preview_loop(client):
    build(client)
    res = rpc(client, "tools/call", {"name": "template_locate", "arguments": {"template_id": "syn", "x": 140, "y": 100}})
    uv = json.loads(res["content"][0]["text"])["uv"]
    res = rpc(client, "tools/call", {"name": "pins_set", "arguments": {
        "template_id": "syn", "piece": "F", "pins": [{"src": uv, "dst": [150, 110]}]}})
    assert not res["isError"] and json.loads(res["content"][0]["text"])["solved"] == ["F", "L"]
    res = rpc(client, "tools/call", {"name": "preview", "arguments": {"template_id": "syn", "overlay": "checker+grid"}})
    assert res["content"][0]["type"] == "image"
    res = rpc(client, "tools/call", {"name": "template_get", "arguments": {"template_id": "syn"}})
    t = json.loads(res["content"][0]["text"])
    assert t["layers"][0]["mesh"]["kind"] == "tri" and "base" not in t["layers"][0]["mesh"]
    res = rpc(client, "tools/call", {"name": "batch", "arguments": {"calls": [
        {"op": "template_publish", "args": {"template_id": "syn"}}]}})
    assert json.loads(res["content"][0]["text"])["results"][0]["ok"]


def test_trimesh_template_roundtrip():
    m = geometry.build_mesh(BODY, 30, 10.0)
    t = Template(image="x.png", layers=[Layer(piece="F", mask=[tuple(p) for p in BODY], mesh=m)])
    again = Template.model_validate_json(t.model_dump_json())
    assert isinstance(again.layer("F").mesh, TriMesh)
    assert np.allclose(again.layer("F").mesh.verts(), m.verts())
