"""fal.ai as the image provider for every step (the person, 2026-12-11: "thêm kết nối với AI fal.ai"): the setup
page's test checks the key itself (free), step 3's reference takes two pictures, the seam tracing follows the setup
page's provider instead of always Codex."""
import base64
import io

import pytest
from PIL import Image

from fullprint.ai import models
from fullprint.ai.fal import FalClient, FalError


def _png(size, colour=(10, 200, 10)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_the_setup_test_checks_the_key_against_fal(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "id:secret")
    seen = []

    def ok(url, headers):
        seen.append((url, headers))
        return {"models": []}
    r = models.image_models("fal", getter=ok, refresh=True)
    assert r["error"] is None and r["models"] == models.FAL_MODELS
    assert seen and seen[0][0].startswith("https://api.fal.ai/v1/models")
    assert seen[0][1] == {"Authorization": "Key id:secret"}

    def bad(url, headers):
        raise RuntimeError('401: {"detail":"invalid key credentials"}')
    r = models.image_models("fal", getter=bad, refresh=True)
    assert r["error"] and "401" in r["error"]  # before: any non-empty FAL_KEY passed


def test_two_pictures_go_as_image_urls_and_the_first_sets_the_frame():
    sent = {}

    def transport(url, payload):
        sent.update(url=url, payload=payload)
        return {"images": [{"url": _png((800, 1000))}]}
    c = FalClient(api_key="k", transport=transport, image_model="fal-ai/nano-banana-pro/edit")
    white, template = Image.new("RGB", (400, 500), "white"), Image.new("RGB", (300, 300), "red")
    out = c.edit_images([white, template], "dress it")
    assert sent["url"].endswith("/fal-ai/nano-banana-pro/edit")
    assert len(sent["payload"]["image_urls"]) == 2 and "image_url" not in sent["payload"]
    assert out.size == white.size
    assert len(c.usage) == 1


def test_kontext_takes_one_picture_only():
    c = FalClient(api_key="k", transport=lambda u, p: {}, image_model="fal-ai/flux-pro/kontext")
    with pytest.raises(FalError, match="one picture"):
        c.edit_images([Image.new("RGB", (10, 10)), Image.new("RGB", (10, 10))], "x")


def test_seam_lines_takes_the_setup_pages_provider(tmp_path, monkeypatch):
    from fullprint.service import Service
    s = Service(tmp_path)
    asked = []
    monkeypatch.setattr(s, "settings", lambda: {"image": {"provider": "fal", "model": "", "quality": ""}})

    def client(provider):
        asked.append(provider)
        raise RuntimeError("stop")
    monkeypatch.setattr(s, "_ai_client", client)
    monkeypatch.setattr(s, "_pix", lambda tid: (None, None, tmp_path, None, None))
    with pytest.raises(RuntimeError, match="stop"):
        s.seam_lines("x")
    assert asked == ["fal"]  # before: always "codex"
