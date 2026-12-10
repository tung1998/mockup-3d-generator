"""More ways to draw the images (the person, 2026-12-10): OpenRouter, Azure OpenAI and any OpenAI-compatible
server beside Codex / OpenAI / Gemini / fal, set up on the settings page."""
import base64
import io

import pytest
from PIL import Image

from fullprint import agent, connections
from fullprint.ai import available, make_client, models
from fullprint.ai.openrouter import OpenRouterClient

ENV = ("OPENROUTER_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_COMPAT_API_KEY",
       "OPENAI_COMPAT_BASE_URL")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):  # noqa: PT004
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(connections, "_ENV0", {k: None for k in connections._ENV0})
    yield
    import os
    for k in ENV:  # connections.apply writes os.environ directly
        os.environ.pop(k, None)


def _b64(size=(64, 80), colour=(200, 10, 10)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_ready_needs_the_key_and_the_address(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k" * 20)
    assert not available()["azure"]  # no endpoint yet
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com")
    assert available()["azure"]
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://localhost:4000/v1")
    assert available()["compat"]  # a local server may take no key
    assert not available()["openrouter"]


def test_azure_and_compat_speak_openai_elsewhere(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k" * 20)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/")
    c = make_client("azure", "my-image-deploy")
    assert c.base_url == "https://res.openai.azure.com/openai/v1" and c.auth == "api-key"
    assert c.image_model == "my-image-deploy" and c.provider == "azure"
    seen = {}
    c.cache_dir = None
    c.transport = lambda url, kw: seen.update(url=url, kw=kw) or {"data": [{"b64_json": _b64()}]}
    c.generate_image("a white tee")
    assert seen["url"] == "https://res.openai.azure.com/openai/v1/images/generations"
    assert seen["kw"]["json"]["model"] == "my-image-deploy"
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://localhost:4000/v1/")
    c2 = make_client("compat")
    assert c2.base_url == "http://localhost:4000/v1" and c2.auth == "bearer"


def test_openrouter_generates_and_edits_through_its_images_endpoint():
    calls = []

    def transport(url, body):
        calls.append((url, body))
        return {"data": [{"b64_json": _b64((80, 100))}], "usage": {"cost": 0.04}}
    c = OpenRouterClient(api_key="x", transport=transport, image_model="bytedance-seed/seedream-4.5")
    img = c.generate_image("a white tee", aspect_ratio="4:5")
    assert img.size == (80, 100) and calls[0][0].endswith("/api/v1/images")
    assert calls[0][1]["aspect_ratio"] == "4:5" and calls[0][1]["model"] == "bytedance-seed/seedream-4.5"
    photo = Image.new("RGB", (300, 200), (10, 200, 10))  # 3:2
    out = c.edit_image(photo, "make it white")
    ref = calls[1][1]["input_references"][0]["image_url"]["url"]
    assert ref.startswith("data:image/png;base64,") and calls[1][1]["aspect_ratio"] == "3:2"
    assert out.size == photo.size  # cropped back to the photo
    assert c.usage[-1]["cost_usd"] == 0.04


def test_model_lists_are_read_from_each_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x" * 20)
    got = {}

    def getter(url, headers):
        got[url] = headers
        return {"data": [{"id": "google/gemini-2.5-flash-image"}, {"id": "bytedance-seed/seedream-4.5"}]}
    r = models.image_models("openrouter", getter=getter, refresh=True)
    assert r["models"] == ["bytedance-seed/seedream-4.5", "google/gemini-2.5-flash-image"] and not r["error"]
    assert any("output_modalities=image" in u for u in got)
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://localhost:4000/v1")
    r = models.image_models("compat", getter=lambda u, h: {"data": [{"id": "flux-dev"}]}, refresh=True)
    assert r["models"] == ["flux-dev"]


def test_the_settings_page_keeps_keys_and_addresses(tmp_path):
    connections.save(tmp_path, {"azure": "a" * 24, "azure_endpoint": "https://res.openai.azure.com"})
    pub = connections.public(tmp_path)
    assert pub["azure"]["set"] and "a" * 24 not in str(pub)  # a key never goes back whole
    assert pub["azure_endpoint"]["value"] == "https://res.openai.azure.com"  # an address does
    with pytest.raises(ValueError):
        connections.save(tmp_path, {"compat_base_url": "localhost:4000"})
    connections.apply(tmp_path, agent.load(tmp_path))
    assert available()["azure"]
    s = agent.save(tmp_path, {"image": {"provider": "openrouter"}})
    assert s["image"]["provider"] == "openrouter"
    with pytest.raises(ValueError):
        agent.save(tmp_path, {"image": {"provider": "midjourney"}})


def test_errors_read_as_what_to_do():
    assert connections.plain_error("ConnectionError: HTTPConnectionPool(...) Connection refused").startswith("Không kết nối")
    assert connections.plain_error("RuntimeError: 401: {bad key}").startswith("Key sai")
    assert connections.plain_error("RuntimeError: OPENROUTER_API_KEY is not set").startswith("Chưa có key")
    assert connections.plain_error("weird") == "weird"
