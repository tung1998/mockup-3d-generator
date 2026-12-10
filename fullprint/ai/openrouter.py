"""OpenRouter: one API key, many image models (Seedream, Flux, gpt-image, Gemini image...), same interface as the
other clients. Images: POST /api/v1/images {model, prompt, aspect_ratio, input_references: [data URLs]} -> data[]
.b64_json (the default response format). Photo edits are image-to-image with the photo as the reference: padded to
the nearest aspect ratio the router takes, then cropped back. vision_json: /chat/completions with a JSON schema."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Callable

import requests
from PIL import Image

from fullprint.ai import closest_shape, crop_back, pad_to, usage
from fullprint.ai.gemini import GeminiError

BASE_URL = "https://openrouter.ai/api/v1"
IMAGE_MODEL = "bytedance-seed/seedream-4.5"
TEXT_MODEL = "google/gemini-2.5-flash"
QUALITIES = ["low", "medium", "high"]
# the router's normalised aspect ratios (providers clamp to their own subset)
RATIOS = {r: (lambda a, b: a / b)(*map(float, r.split(":")))
          for r in ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9")}
Transport = Callable[[str, dict], dict]


class OpenRouterError(GeminiError):
    """Subclasses GeminiError so the steps' `except GeminiError` handles it too."""


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenRouterClient:
    transparent_images = False

    def __init__(self, api_key: str | None = None, transport: Transport | None = None, cache_dir: Path | None = None,
                 image_model: str | None = None, text_model: str | None = None, quality: str | None = None,
                 timeout: int = 300):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.transport = transport or self._http
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.image_model = image_model or os.environ.get("OPENROUTER_IMAGE_MODEL") or IMAGE_MODEL
        self.text_model = text_model or os.environ.get("OPENROUTER_TEXT_MODEL") or TEXT_MODEL
        self.quality = quality or None
        self.timeout = timeout
        self.usage: list[dict] = []
        self._prices = usage.load_prices()

    def _http(self, url: str, body: dict) -> dict:
        if not self.api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set")
        for attempt in range(3):
            r = requests.post(url, json=body, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.api_key}", "X-Title": "fullprint"})
            if r.status_code in (429, 500, 502, 503, 504, 524, 529) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if not r.ok:
                raise OpenRouterError(f"OpenRouter {r.status_code}: {r.text[:500]}")
            return r.json()
        raise OpenRouterError("unreachable")

    def _call(self, path: str, body: dict, attempt: int = 0) -> dict:
        cache_file = None
        if self.cache_dir:
            h = hashlib.sha256(f"{path}|{attempt}|{json.dumps(body, sort_keys=True)}".encode()).hexdigest()
            cache_file = self.cache_dir / f"{h}.json"
            if cache_file.exists():
                resp = json.loads(cache_file.read_text())
                self._log(path, body, resp, True)
                return resp
        resp = self.transport(f"{BASE_URL}/{path}", body)
        if cache_file:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(resp))
        self._log(path, body, resp, False)
        return resp

    def _log(self, path: str, body: dict, resp: dict, cached: bool) -> None:
        u = resp.get("usage") or {}
        rec = usage.record("openrouter", body.get("model", "?"), path,
                           {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0),
                            "thinking": 0, "image_output": u.get("completion_tokens", 0) if path == "images" else 0},
                           cached, self._prices)
        if not cached and u.get("cost") is not None:  # the router reports what it billed
            rec["cost_usd"] = float(u["cost"])
        self.usage.append(rec)

    def _image(self, resp: dict) -> Image.Image:
        for item in resp.get("data") or []:
            if item.get("b64_json"):
                return Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert("RGB")
            if item.get("url"):  # a signed URL when the router chose it
                r = requests.get(item["url"], timeout=self.timeout)
                r.raise_for_status()
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        raise OpenRouterError(f"no image in OpenRouter response: {json.dumps(resp)[:300]}")

    def _body(self, prompt: str, ratio: str) -> dict:
        body = {"model": self.image_model, "prompt": prompt, "n": 1, "aspect_ratio": ratio}
        if self.quality:
            body["quality"] = self.quality
        return body

    def generate_image(self, prompt: str, attempt: int = 0, aspect_ratio: str | None = None, **_) -> Image.Image:
        ratio = aspect_ratio if aspect_ratio in RATIOS else "4:5"
        return self._image(self._call("images", self._body(prompt, ratio), attempt))

    def edit_image(self, image: Image.Image, prompt: str, attempt: int = 0, aspect_ratio: str | None = None,
                   **_) -> Image.Image:
        """The photo as the reference image; padded to the nearest ratio the router takes, cropped back."""
        if aspect_ratio in RATIOS:
            padded, box, ratio = image, None, aspect_ratio
        else:
            ratio = closest_shape(image, RATIOS)
            padded, box = pad_to(image, RATIOS[ratio])
        body = self._body(prompt, ratio) | {"input_references": [
            {"type": "image_url", "image_url": {"url": _data_url(padded)}}]}
        out = self._image(self._call("images", body, attempt))
        return out if box is None else crop_back(out, padded, box, image.size)

    def vision_json(self, images: list[Image.Image], prompt: str, schema: dict, attempt: int = 0,
                    thinking: str | None = None):
        from fullprint.ai.openai import _json_schema
        content = [{"type": "image_url", "image_url": {"url": _data_url(img)}} for img in images]
        body = {"model": self.text_model,
                "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "answer", "schema": _json_schema(schema)}}}
        resp = self._call("chat/completions", body, attempt)
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise OpenRouterError(f"OpenRouter returned invalid JSON: {text[:300]}") from exc
