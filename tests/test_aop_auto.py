"""The automatic build (fullprint/auto.py) with a scripted AI: one photo in, a published template out."""
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from fullprint.server import create_app
from tests.test_aop_editing import data_url, photo


class FakeAI:
    """Answers the look (rough outlines a few px off, the hand as a thing in front) then the review."""

    def __init__(self, score=9):
        self.usage, self.calls, self.score = [], [], score

    def vision_json(self, images, prompt, schema, **kw):
        self.calls.append((len(images), prompt[:40]))
        self.usage.append({"cost_usd": 0.001})
        if "score" in schema["properties"]:
            return {"score": self.score, "problems": ["fine"], "pieces": [], "occluders": []}
        return {"garment": "sweatshirt", "colour": "red", "garment_box": [26, 36, 204, 224],
                "pieces": [{"piece": "F", "code": "F", "printable": True, "z": 10,
                            "polygon": [[84, 44], [196, 42], [198, 216], [82, 218]]},
                           {"piece": "L", "code": "L", "printable": True, "z": 20,
                            "polygon": [[33, 44], [84, 44], [82, 156], [34, 158]]},
                           {"piece": "nonsense", "code": "F", "printable": True, "z": 1, "polygon": [[1, 1]]}],
                "occluders": [[[115, 145], [165, 145], [165, 190], [115, 190]]],
                "seams": [{"a": "F", "b": "L"}], "notes": ""}


def test_auto_build_publishes_a_template(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        assert c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"}).status_code == 200
        ai = FakeAI()
        job = app.state.aop.auto_job("auto", client=ai, review_rounds=1, method="outline")
        job = c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()
        assert job["status"] == "done", job
        steps = [s["step"] for s in job["result"]["auto"]["steps"]]
        assert steps == ["look", "segment", "pieces", "seams", "light", "review 1", "publish"]
        assert [s for s in job["result"]["seams"] if s["linked"]][0]["jump"] == 0
        assert job["result"]["auto"]["cost_usd"] == 0.002 and len(ai.calls) == 2
        t = c.get("/templates/auto").json()
        assert [l["piece"] for l in t["layers"]] == ["F", "L"] and t["versions"][0]["version"] == 1
        assert t["shading"] == "shading.png" and t["pxPerUnit"] > 1
        r = c.post("/render", json={"templateId": "auto", "color": "#000000",
                                    "design": {"mode": "pattern", "image": data_url(photo()), "tile": 5}})
        assert r.status_code == 200 and r.headers["x-template-version"] == "1"
        loc = c.get("/templates/auto/locate", params={"x": 140, "y": 165}).json()
        assert loc["piece"] is None  # the hand in front is not garment
        assert c.get("/templates/auto/locate", params={"x": 140, "y": 100}).json()["piece"] == "F"


def test_auto_review_rebuilds_on_a_low_score(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        ai = FakeAI(score=4)
        ai_look = ai.vision_json

        def answer(images, prompt, schema, **kw):
            out = ai_look(images, prompt, schema)
            if "score" in schema["properties"]:
                out["pieces"] = [{"piece": "F", "code": "F", "printable": True, "z": 10,
                                  "polygon": [[80, 40], [200, 40], [200, 220], [80, 220]]}]
            return out
        ai.vision_json = answer
        job = app.state.aop.auto_job("auto", client=ai, review_rounds=2, method="outline")
        job = c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()
        steps = [s["step"] for s in job["result"]["auto"]["steps"]]
        assert steps.count("review 1") == 1 and steps.count("pieces") == 3  # rebuilt after each low review
        assert [l["piece"] for l in c.get("/templates/auto").json()["layers"]] == ["F"]


def test_auto_route_refuses_an_unset_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with TestClient(create_app(tmp_path / "aop"), base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        r = c.post("/templates/auto/auto", json={"provider": "gemini"})
        assert r.status_code == 422 and "not set up" in r.json()["error"]
        assert c.post("/templates/auto/auto", json={"provider": "nope"}).status_code == 422


def test_runs_list_pages_and_thumbnail(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto", "name": "red"})
        assert c.get("/templates").json()[0]["auto"] is None
        job = app.state.aop.auto_job("auto", client=FakeAI(), review_rounds=1, method="outline")
        c.get(f"/jobs/{job['id']}", params={"wait": 60})
        run = c.get("/templates").json()[0]
        assert run["name"] == "red" and run["auto"]["status"] == "done" and run["auto"]["score"] == 9
        assert [s["step"] for s in run["auto"]["steps"]][:2] == ["look", "segment"] and run["created"] > 0
        thumb = c.get("/templates/auto/image", params={"max": 64})
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        assert "Tải ảnh áo" in c.get("/app").text and c.get("/", follow_redirects=False).status_code == 307


def test_a_failed_auto_build_is_listed(tmp_path):
    class Broken(FakeAI):
        def vision_json(self, *a, **k):
            return {"garment": "", "colour": "", "garment_box": [], "pieces": [], "occluders": [], "seams": [],
                    "notes": ""}
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        job = app.state.aop.auto_job("auto", client=Broken(), method="outline")
        assert c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()["status"] == "failed"
        run = c.get("/templates").json()[0]
        assert run["auto"]["status"] == "failed" and "no garment piece" in run["auto"]["error"]


class Painter(FakeAI):
    """The image model of the paint method: the synthetic photo's panels as flat colours (body red, the sleeve
    on the viewer's left blue = the wearer's R, the hand black), 2 px off like a real model's output."""

    def edit_image(self, image, prompt, **kw):
        self.calls.append(("edit", prompt[:30]))
        self.usage.append({"cost_usd": 0.0})
        if "plain white" in prompt:  # step 1: the garment made white, nothing moved
            a = np.asarray(image.convert("RGB")).copy()
            red = (np.abs(a.astype(int) - (150, 40, 38)).sum(-1) < 60) | (np.abs(a.astype(int) - (110, 28, 26)).sum(-1) < 40)
            a[red] = (240, 240, 240)
            return Image.fromarray(a)
        a = np.zeros((260, 240, 3), np.uint8)
        a[42:223, 82:203] = (255, 0, 0)
        a[42:163, 32:83] = (0, 0, 255)
        a[205:223, 82:203] = (0, 255, 255)   # a hem band
        a[152:187, 122:162] = 0              # the hand in front
        return Image.fromarray(a)


def test_paint_build_makes_pixel_layers(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        ai = Painter()
        job = app.state.aop.auto_job("auto", client=ai)
        job = c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()
        assert job["status"] == "done", job
        steps = [s["step"] for s in job["result"]["auto"]["steps"]]
        assert steps == ["normalize", "paint", "layers", "pieces", "seams", "surface", "light", "publish"]
        assert c.get("/templates/auto/files/white").status_code == 200
        assert c.get("/templates/auto/files/original", params={"max": 64}).headers["content-type"] == "image/jpeg"
        assert c.get("/templates/auto/files/template").status_code == 404
        img = np.asarray(Image.open(__import__("io").BytesIO(c.get("/templates/auto/image").content)).convert("RGB"))
        assert tuple(img[100, 150]) == (240, 240, 240)  # after normalising, the template IS the white photo
        light = [x for x in job["result"]["auto"]["steps"] if x["step"] == "light"][0]
        assert light["source"] == "image"  # lit by its own folds
        t = c.get("/templates/auto").json()
        assert sorted(l["piece"] for l in t["layers"]) == ["F", "R", "hem"]
        assert [s for s in job["result"]["seams"] if s["linked"]]  # linked; the surface step then lays each tube piece on its own (cut-and-sew: no run-on across)
        names = c.get("/templates/auto/layers").json()
        assert set(names) == {"F", "R", "hem", "overlay"}
        f = np.asarray(Image.open(__import__("io").BytesIO(c.get("/templates/auto/layers/F").content)))
        assert f.shape[2] == 4 and f[100, 150, 3] == 255 and f[100, 50, 3] == 0 and f[10, 10, 3] == 0
        assert f[167, 140, 3] == 0  # the hand is not the body
        # the map was 2 px off: the layers follow the photo's own edges
        assert f[100, 198, 3] > 200 and f[100, 203, 3] == 0  # the body's right edge is the photo's (x = 200)
        assert c.get("/templates/auto/layers/..%2Ftemplate").status_code == 404


def test_labels_round_trip_and_a_pixel_edit(tmp_path):
    import io
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        job = app.state.aop.auto_job("auto", client=Painter())
        assert c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()["status"] == "done"
        legend = c.get("/templates/auto/labels", params={"legend": 1}).json()
        rgb = {l["piece"]: tuple(l["rgb"]) for l in legend}
        r = c.get("/templates/auto/labels")
        assert r.headers["content-type"] == "image/png"
        m = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).copy()
        assert m.shape == (260, 240, 3) and tuple(m[100, 150]) == rgb["F"] and tuple(m[10, 10]) == (0, 0, 0)
        assert tuple(m[167, 140]) == (0, 0, 0)  # the hand
        # by hand: one exact pixel more of the body (on the backdrop), a 3x3 block of the body taken out
        m[100, 205] = rgb["F"]
        m[60:63, 120:123] = 0
        res = c.put("/templates/auto/labels", json={"image": data_url(Image.fromarray(m))}).json()
        assert "F" in res["pieces"]["added"], res
        t = c.get("/templates/auto").json()
        front = next(l for l in t["layers"] if l["piece"] == "F")
        assert front["mask"] == {"png": "mask-F.png"}  # pixel-exact, not a polygon
        back = np.asarray(Image.open(io.BytesIO(c.get("/templates/auto/labels").content)).convert("RGB"))
        assert (back == m).all()  # what was painted is what is kept
        g = np.asarray(Image.open(tmp_path / "aop" / "templates" / "auto" / "garment.png"))
        assert g[100, 205] == 255 and g[61, 121] == 0
        assert c.post("/render", json={"templateId": "auto", "design": {"mode": "checker"}}).status_code == 200
        bad = c.put("/templates/auto/labels", json={"image": data_url(Image.new("RGB", (10, 10)))})
        assert bad.status_code == 422 and "the photo 240x260" in bad.json()["error"]
        assert c.get("/pixels").status_code == 200
