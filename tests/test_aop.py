"""AOP mockups (fullprint): the template checks, the render (seams, designs, print files), the standalone REST API
+ MCP tools. A synthetic two-piece garment: a body F and a
sleeve S sewn along x = 60, both mapped by pattern = ((x - 60) / 2, (y - 20) / 2), so a design runs on across it."""
import base64
import io
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fullprint import render as R
from fullprint import template as T
from fullprint.mcp_tools import TOOLS
from fullprint.server import create_app
from fullprint.service import AopError, Service

HEADERS = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-06-18"}


def data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def photo() -> Image.Image:
    a = np.full((130, 200, 3), 120, np.uint8)
    a[20:111, 60:141] = 235  # body
    a[20:81, 20:61] = 225    # sleeve
    a[60:70, 80:120] = 200   # a fold
    return Image.fromarray(a)


def to_pattern(x, y):
    return [(x - 60) / 2, (y - 20) / 2]


def template_json(sleeve_shift: float = 0.0, image: str | None = None) -> dict:
    body = [(60 + 40 * c, 20 + 30 * r) for r in range(4) for c in range(3)]
    sleeve = [(60 - 20 * r, 20 + 30 * c) for r in range(3) for c in range(3)]
    return {"id": "two-piece", "image": image or data_url(photo()), "colorRegionMask": "layers",
            "sizes": {"S": 0.9, "M": 1.0},
            "layers": [
                {"piece": "F", "mesh": {"cols": 3, "rows": 4, "points": body,
                                        "uv": [to_pattern(x, y) for x, y in body]}},
                {"piece": "S", "mesh": {"cols": 3, "rows": 3, "points": sleeve,
                                        "uv": [[u + sleeve_shift, v] for u, v in (to_pattern(x, y) for x, y in sleeve)]}},
                {"piece": "trim", "printable": False, "mask": [(60, 100), (140, 100), (140, 110), (60, 110)]},
            ]}


def stripes(w: int = 64) -> Image.Image:
    a = np.zeros((w, w, 4), np.uint8)
    a[..., 3] = 255
    a[:, : w // 2, 0] = 255   # red | blue halves: a period of `tile` pattern units
    a[:, w // 2:, 2] = 255
    return Image.fromarray(a)


def prepared(**kw) -> R.Prepared:
    t = T.Template.model_validate(template_json(**kw))
    svc = Service.__new__(Service)
    return R.prepare(t, photo(), lambda src: Service.read_image(svc, src))


# --- template ---------------------------------------------------------------------------------------------------------------
def test_seams_shared_and_continuous():
    t = T.Template.model_validate(template_json())
    (s,) = T.seams(t)
    assert (s["a"], s["b"], s["shared"], s["continuous"]) == ("F", "S", 3, True)
    assert T.warnings(t, (200, 130)) == []


def test_a_pattern_jump_at_a_seam_is_reported():
    t = T.Template.model_validate(template_json(sleeve_shift=3))
    (s,) = T.seams(t)
    assert not s["continuous"] and s["jump"] == pytest.approx(3)
    assert any("jumps 3.0" in w for w in T.warnings(t, (200, 130)))


def test_template_rules():
    bad = template_json()
    bad["layers"][0]["mesh"]["points"] = bad["layers"][0]["mesh"]["points"][:-1]
    with pytest.raises(ValueError, match="rows\\*cols"):
        T.Template.model_validate(bad)
    bad = template_json()
    del bad["layers"][1]["mesh"]
    with pytest.raises(ValueError, match="needs a mesh"):
        T.Template.model_validate(bad)
    bad = template_json()
    bad["layers"][1]["piece"] = "F"
    with pytest.raises(ValueError, match="each piece once"):
        T.Template.model_validate(bad)


def test_rasterise_interpolates_the_pattern():
    mesh = T.Template.model_validate(template_json()).layer("F").mesh
    box, pattern, uv, cover = T.rasterise(mesh, (200, 130))
    x0, y0 = box[:2]
    for x, y in ((61, 21), (100, 65), (139, 109)):
        np.testing.assert_allclose(pattern[y - y0, x - x0], to_pattern(x, y), atol=1e-4)
    np.testing.assert_allclose(uv[50 - y0, 100 - x0], [0.5, 1 / 3], atol=1e-4)
    assert cover[65 - y0, 100 - x0] == 1 and np.isnan(pattern[0, 0]).all() == (cover[0, 0] == 0)


def test_folds_are_warned():
    t = template_json()
    pts = t["layers"][0]["mesh"]["points"]
    pts[4] = (150, 52)  # the middle node pulled past its right neighbour
    assert any("fold" in w for w in T.warnings(T.Template.model_validate(t), (200, 130)))


# --- render -----------------------------------------------------------------------------------------------------------------
def test_pattern_runs_on_across_the_seam():
    prep = prepared()
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 8, "offset": [2, 0]}
    img, _ = R.render(prep, design, lambda s: Service.read_image(Service.__new__(Service), s))
    a = np.asarray(img).astype(int)
    # one tile = 8 units = 16 px from the offset: red [2, 6), blue [6, 10), so blue on [-2, 2) around the seam
    for y in (25, 47, 75):  # just left / right of the seam (x = 60): the same stripe
        assert np.abs(a[y, 58] - a[y, 62]).max() < 40 and a[y, 58][2] > 150, (y, a[y, 58], a[y, 62])
    assert a[47, 66][0] > 150 and a[47, 74][2] > 150 and a[47, 52][0] > 150


def test_checker_cells_continue_across_the_seam():
    prep = prepared()
    src = R.checker(prep.template, cell=6)  # cells from the pattern's x0 = -20: the seam (0) inside [-2, 4)
    img = R.mockup(prep, src, "#ffffff").astype(int)
    lum = img.mean(-1)
    for y in (27, 33, 57, 63):  # inside a cell row: the parity is the same on both sides of x = 60
        assert (lum[y, 57] < 90) == (lum[y, 63] < 90)


def test_garment_colour_and_shading():
    prep = prepared()
    img = R.mockup(prep, None, "#ff0000").astype(int)
    assert img[5, 5].tolist() == [120, 120, 120]          # the backdrop is the photo
    assert img[40, 100, 0] > 200 and img[40, 100, 1] < 30  # unprinted garment: the colour
    assert img[65, 100, 0] < img[40, 100, 0]               # the fold's shading kept
    assert img[105, 100, 0] > 200                          # the non-printable trim: the colour too


def test_per_piece_and_artwork_designs():
    prep = prepared()
    read = lambda s: Service.read_image(Service.__new__(Service), s)  # noqa: E731
    green = data_url(Image.new("RGBA", (10, 10), (0, 255, 0, 255)))
    img, _ = R.render(prep, {"mode": "perPiece", "pieces": {"S": green}}, read, "#ffffff")
    a = np.asarray(img).astype(int)
    assert a[50, 40, 1] > 200 and a[50, 40, 0] < 40  # the sleeve green
    assert a[40, 100].min() > 200                     # the body unprinted (white)
    img, _ = R.render(prep, {"mode": "artwork", "image": data_url(stripes())}, read)
    assert np.asarray(img)[40, 100, 2] > 150 or np.asarray(img)[40, 100, 0] > 150
    with pytest.raises(R.DesignError, match="no printable piece"):
        R.make_source(prep, {"mode": "perPiece", "pieces": {"trim": green}}, read)
    with pytest.raises(R.DesignError, match="design.mode"):
        R.make_source(prep, {"mode": "nope"}, read)


def test_print_files_one_per_piece_graded():
    prep = prepared()
    read = lambda s: Service.read_image(Service.__new__(Service), s)  # noqa: E731
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 8}
    files = {f.piece: f.image for f in R.print_files(prep, design, read, None, dpi=25.4)}  # 10 px per cm
    assert set(files) == {"F", "S"}
    assert files["F"].size == (401, 451) and files["F"].mode == "RGBA"
    small = {f.piece: f.image for f in R.print_files(prep, design, read, "S", dpi=25.4)}
    assert small["F"].size == (361, 406)
    with pytest.raises(R.DesignError, match="size"):
        R.print_files(prep, design, read, "XXL")


def test_previews():
    prep = prepared()
    for overlay in ("checker", "grid", "masks"):
        assert R.preview(prep, overlay).size == (200, 130)
    with pytest.raises(R.DesignError):
        R.preview(prep, "nope")


# --- sources ----------------------------------------------------------------------------------------------------------------
def test_sources_local_paths_need_a_read_root(tmp_path):
    (tmp_path / "in").mkdir()
    photo().save(tmp_path / "in" / "p.png")
    svc = Service(tmp_path / "root")
    with pytest.raises(AopError, match="local paths are off"):
        svc.read_image("p.png")
    svc = Service(tmp_path / "root", [tmp_path / "in"])
    assert svc.read_image("p.png").size == (200, 130)
    with pytest.raises(AopError):
        svc.read_image("../in/../../etc/passwd")
    with pytest.raises(AopError, match="not a public address"):
        svc.read_image("http://127.0.0.1/x.png")
    with pytest.raises(AopError, match="base64"):
        svc.read_image("data:image/png;base64,@@@")


# --- the standalone REST API + MCP ------------------------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "aop"), base_url="http://127.0.0.1:8090") as c:
        yield c


def test_rest_flow(client):
    r = client.post("/templates", json={"template": template_json()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id"] == "two-piece" and body["warnings"] == [] and body["seams"][0]["continuous"]
    assert client.get("/templates").json()[0]["pieces"] == ["F", "S", "trim"]
    assert client.get("/templates/two-piece").json()["image"] == "image.png"
    for overlay in ("checker", "grid", "masks"):
        r = client.get(f"/templates/two-piece/preview?overlay={overlay}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 8}
    t0 = time.perf_counter()
    r = client.post("/render", json={"templateId": "two-piece", "design": design, "color": "#222222"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert time.perf_counter() - t0 < 2 and float(r.headers["x-render-ms"]) < 2000
    assert Image.open(io.BytesIO(r.content)).size == (200, 130)
    job = client.post("/render", json={"templateId": "two-piece", "design": design, "async": True}).json()
    job = client.get(f"/jobs/{job['id']}?wait=10").json()
    assert job["status"] == "done" and job["result"]["files"][0]["name"] == "mockup.png"
    r = client.post("/print-files", json={"templateId": "two-piece", "design": design, "size": "M", "dpi": 25.4})
    job = r.json()
    assert job["status"] == "done", job
    names = [f["name"] for f in job["result"]["files"]]
    assert names == ["F-M.png", "S-M.png"]
    f = client.get(f"/jobs/{job['id']}/files/F-M.png")
    assert f.status_code == 200 and Image.open(io.BytesIO(f.content)).size == (401, 451)


def test_rest_refusals(client):
    assert client.get("/templates/missing/preview").status_code == 404
    assert client.get("/templates/..%2F..%2Fetc/preview").status_code == 404
    assert client.post("/templates", json={"template": {"image": "x"}}).status_code == 404  # no read root
    r = client.post("/templates", json={"template": {**template_json(), "layers": [{"piece": "F"}]}})
    assert r.status_code == 422 and "mesh" in r.json()["error"]
    client.post("/templates", json={"template": template_json()})
    r = client.post("/render", json={"templateId": "two-piece", "design": {"mode": "pattern"}})
    assert r.status_code == 422 and "design.image" in r.json()["error"]
    r = client.post("/render", json={"templateId": "two-piece", "color": "red",
                                     "design": {"mode": "pattern", "image": data_url(stripes())}})
    assert r.status_code == 422 and "color" in r.json()["error"]
    r = client.post("/render", json={"templateId": "two-piece", "design": {"mode": "pattern", "image": "x.png"}})
    assert r.status_code == 404 and "local paths are off" in r.json()["error"]
    assert client.get("/jobs/nope").status_code == 404
    r = client.post("/templates", json={"imageUrl": data_url(photo())})
    assert r.status_code == 200 and r.json()["pieces"] == []
    r = client.get(f"/templates/{r.json()['id']}/preview?overlay=checker")
    assert r.status_code == 422 and "no printable piece" in r.json()["error"]


def test_token(tmp_path, monkeypatch):
    monkeypatch.delenv("MOCKGEN_AOP_TOKEN", raising=False)  # create_app sets it for its agents
    with TestClient(create_app(tmp_path / "aop", token="s3cret")) as c:
        assert c.get("/templates").status_code == 401
        assert c.get("/templates", headers={"authorization": "Bearer s3cret"}).status_code == 200


def rpc(client, method, params=None, auth=None, path="/mcp"):
    headers = {**HEADERS, **({"authorization": auth} if auth else {})}
    r = client.post(path, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    assert r.status_code == 200, r.text
    return r.json()["result"]


def test_mcp_tools_return_images(client):
    tools = {t["name"] for t in rpc(client, "tools/list")["tools"]}
    assert tools == set(TOOLS)
    res = rpc(client, "tools/call", {"name": "template_create", "arguments": {"template": template_json()}})
    assert not res["isError"] and json.loads(res["content"][0]["text"])["id"] == "two-piece"
    res = rpc(client, "tools/call", {"name": "preview", "arguments": {"template_id": "two-piece"}})
    assert res["content"][0]["type"] == "image" and res["content"][0]["mimeType"] == "image/jpeg"
    design = {"mode": "pattern", "image": data_url(stripes()), "tile": 8}
    res = rpc(client, "tools/call", {"name": "mockup_render",
                                     "arguments": {"template_id": "two-piece", "design": design}})
    assert not res["isError"] and res["content"][0]["type"] == "image"
    Image.open(io.BytesIO(base64.b64decode(res["content"][0]["data"]))).verify()
    assert "render_ms" in json.loads(res["content"][1]["text"])
    res = rpc(client, "tools/call", {"name": "print_files_render",
                                     "arguments": {"template_id": "two-piece", "design": design, "dpi": 25.4}})
    job = json.loads(res["content"][0]["text"])
    res = rpc(client, "tools/call", {"name": "jobs_wait", "arguments": {"job_id": job["id"], "timeout_s": 10}})
    assert json.loads(res["content"][0]["text"])["status"] == "done"
    res = rpc(client, "tools/call", {"name": "preview", "arguments": {"template_id": "missing"}})
    assert res["isError"] and '"status": 404' in res["content"][0]["text"]
