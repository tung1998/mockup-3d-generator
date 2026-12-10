"""aop_view / aop_pixels before step 2 (round 33): step 1's agent doubted the alignment check but both answered 409
(no panel map yet), so it could not zoom on original vs white. They now work on an empty map; defects / seams still
need one."""
from fastapi.testclient import TestClient

from fullprint.server import create_app
from tests.test_aop_editing import data_url, photo


def test_view_and_pixels_work_before_the_split(tmp_path):
    app = create_app(tmp_path / "aop")
    with TestClient(app, base_url="http://127.0.0.1:8090") as c:
        c.post("/templates", json={"imageUrl": data_url(photo()), "id": "fresh"})
        r = c.post("/templates/fresh/pixels/view", json={"box": [0, 0, 40, 40], "scale": 4})
        assert r.status_code == 200, r.text  # 409 before
        r = c.post("/templates/fresh/pixels/info", json={"points": [[5, 5]]})
        assert r.status_code == 200, r.text
        got = r.json()
        rows = got["points"] if isinstance(got, dict) else got
        assert rows[0]["piece"] == "none"
        assert c.post("/templates/fresh/pixels/view", json={"defects": True}).status_code == 409
