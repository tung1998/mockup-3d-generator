"""A pixel-map piece (tab 2) keeps its pixels whatever its mesh does: the mesh only bends the design."""
import numpy as np
from fastapi.testclient import TestClient

from fullprint.server import create_app
from tests.test_aop_auto import Painter
from tests.test_aop_editing import data_url, photo


def test_design_outline_edit_keeps_the_piece(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        job = app.state.aop.auto_job("auto", client=Painter())
        assert c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()["status"] == "done"
        svc = app.state.aop
        before = svc.prepared("auto")
        a0 = {m.piece: (m.box, (m.alpha > 0.5).sum()) for m in before.maps}
        t = c.get("/templates/auto").json()
        f = next(l for l in t["layers"] if l["piece"] == "F")
        mask_before = f["mask"]
        # shrink the design outline to a small square in the middle of the body
        r = c.patch("/templates/auto/pieces/F", json={"polygon": [[120, 80], [180, 80], [180, 140], [120, 140]]})
        assert r.status_code == 200, r.text
        t2 = c.get("/templates/auto").json()
        f2 = next(l for l in t2["layers"] if l["piece"] == "F")
        assert f2["mask"] == mask_before  # the piece's pixels are untouched
        after = svc.prepared("auto")
        m = next(x for x in after.maps if x.piece == "F")
        assert abs(int((m.alpha > 0.5).sum()) - int(a0["F"][1])) <= 2  # still covers the whole piece
        assert not np.isnan(m.pattern[m.alpha > 0.5][:, 0]).any()  # the design reaches every px of it


def test_light_layers_are_transparent_pngs(tmp_path):
    import io
    from PIL import Image
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "auto"})
        job = app.state.aop.auto_job("auto", client=Painter())
        assert c.get(f"/jobs/{job['id']}", params={"wait": 60}).json()["status"] == "done"
        g = np.asarray(Image.open(io.BytesIO(c.get("/templates/auto/files/garment").content)))
        assert g.shape[2] == 4 and g[5, 5, 3] == 0 and g[100, 150, 3] == 255  # the garment layer, cut out
        for name, colour in (("shadow", 0), ("highlight", 255)):
            r = c.get(f"/templates/auto/files/{name}")
            assert r.status_code == 200 and r.headers["content-type"] == "image/png"
            a = np.asarray(Image.open(io.BytesIO(r.content)))
            assert a.shape[2] == 4 and a[5, 5, 3] == 0  # off the garment: transparent
            assert (a[..., 0][a[..., 3] > 0] == colour).all()
