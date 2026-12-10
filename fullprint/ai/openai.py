"""OpenAI client with the same interface as GeminiClient, mirroring backend-apis OpenAiImageProvider /
OpenAIImageService (gpt-image-1, /images/generations + /images/edits, PORTRAIT 1024x1536)."""
import base64
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Callable

import requests
from PIL import Image

from fullprint.ai import closest_shape, crop_back, pad_to, usage
from fullprint.ai.gemini import GeminiError

BASE_URL = "https://api.openai.com/v1"
IMAGE_MODEL = "gpt-image-1"
TEXT_MODEL = "gpt-5"
PORTRAIT = (1024, 1536)
SIZES = [(1024, 1024), (1536, 1024), PORTRAIT]  # the only output sizes gpt-image-1 offers
QUALITY = "high"
# Transport(url, requests.post kwargs) -> response json
Transport = Callable[[str, dict], dict]


class OpenAIError(GeminiError):
    """Subclasses GeminiError so the steps' existing `except GeminiError` handles both providers."""


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _json_schema(schema):
    """Gemini schema (type: "OBJECT") -> JSON Schema (type: "object")."""
    if isinstance(schema, dict):
        return {k: (v.lower() if k == "type" and isinstance(v, str) else _json_schema(v)) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_json_schema(v) for v in schema]
    return schema


class OpenAIClient:
    transparent_images = True  # edit_image(transparent=True) gives a PNG with alpha

    def __init__(self, api_key=None, transport: Transport | None = None, cache_dir: Path | None = None,
                 image_model: str | None = None, text_model: str | None = None, timeout: int = 300,
                 quality: str = QUALITY, base_url: str | None = None, auth: str = "bearer",
                 provider: str = "openai"):
        """`base_url` / `auth` ("bearer" | "api-key" header) / `provider`: the same API elsewhere (Azure OpenAI's v1
        API, an OpenAI-compatible server)."""
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or BASE_URL).rstrip("/")
        self.auth = auth
        self.provider = provider
        self.transport = transport or self._http
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.image_model = image_model or os.environ.get("OPENAI_IMAGE_MODEL") or IMAGE_MODEL
        self.text_model = text_model or os.environ.get("OPENAI_TEXT_MODEL") or TEXT_MODEL
        self.timeout = timeout
        self.quality = quality  # gpt-image quality of every image call: low | medium | high
        self.usage: list[dict] = []  # one record per call, read by the pipeline per step
        self._prices = usage.load_prices()

    def _http(self, url: str, kwargs: dict) -> dict:
        if not self.api_key:
            raise OpenAIError(f"{self.provider}: no API key set")
        headers = {"api-key": self.api_key} if self.auth == "api-key" else {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(3):
            r = requests.post(url, headers=headers, timeout=self.timeout, **kwargs)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if not r.ok:
                raise OpenAIError(f"{self.provider} {r.status_code}: {r.text[:500]}")
            return r.json()
        raise OpenAIError("unreachable")

    def _call(self, path: str, kwargs: dict, attempt: int = 0) -> dict:
        """`attempt` only salts the cache key, so a retry is a real new request, not the cached bad answer."""
        url = f"{self.base_url}/{path}"
        cache_file = None
        if self.cache_dir:
            h = hashlib.sha256(f"{self.base_url}|{path}|{attempt}|".encode() if self.provider != "openai"
                               else f"{path}|{attempt}|".encode())
            h.update(json.dumps(kwargs.get("json") or kwargs.get("data"), sort_keys=True).encode())
            for _, (_, data, _) in kwargs.get("files", []):
                h.update(data)
            cache_file = self.cache_dir / f"{h.hexdigest()}.json"
            if cache_file.exists():
                resp = json.loads(cache_file.read_text())
                self._log(path, kwargs, resp, cached=True)
                return resp
        resp = self.transport(url, kwargs)
        if cache_file:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(resp))
        self._log(path, kwargs, resp, cached=False)
        return resp

    def _log(self, path: str, kwargs: dict, resp: dict, cached: bool) -> None:
        model = (kwargs.get("json") or kwargs.get("data") or {}).get("model", "?")
        self.usage.append(usage.record(self.provider, model, path, usage.from_openai(resp, path), cached, self._prices))

    def _image(self, resp: dict, mode: str = "RGB") -> Image.Image:
        for item in resp.get("data", []):
            if item.get("b64_json"):
                return Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert(mode)
        raise OpenAIError(f"no image in OpenAI response: {json.dumps(resp)[:300]}")

    def generate_image(self, prompt: str, attempt: int = 0, aspect_ratio: str | None = None, **_) -> Image.Image:
        """`aspect_ratio` (width:height): the output size nearest it (portrait when none)."""
        size = PORTRAIT
        if aspect_ratio:
            a, b = (int(v) for v in aspect_ratio.split(":"))
            size = min(SIZES, key=lambda s: abs(math.log(s[0] / s[1] / (a / b))))
        body = {"model": self.image_model, "prompt": prompt, "n": 1,
                "size": f"{size[0]}x{size[1]}", "quality": self.quality}
        return self._image(self._call("images/generations", {"json": body}, attempt))

    def edit_image(self, image: Image.Image, prompt: str, attempt: int = 0, transparent: bool = False,
                   aspect_ratio: str | None = None, **_) -> Image.Image:
        """OpenAI only outputs fixed sizes: pad to the closest one so nothing is stretched, then crop back. `transparent`:
        a PNG with alpha (RGBA). `aspect_ratio` (one of SIZES' shapes): the photo goes as it is and the model draws a
        new frame of that size (source.reframe)."""
        if aspect_ratio:
            a, b = (int(v) for v in aspect_ratio.split(":"))
            size = min(SIZES, key=lambda s: abs(math.log(s[0] / s[1] / (a / b))))
            padded, box, sent = image, None, image
        else:
            size = closest_shape(image, {s: s[0] / s[1] for s in SIZES})
            padded, box = pad_to(image, size[0] / size[1])
            sent = padded.resize(size, Image.LANCZOS)
        data = {"model": self.image_model, "prompt": prompt, "n": "1",
                "size": f"{size[0]}x{size[1]}", "quality": self.quality, "input_fidelity": "high"}
        if transparent:
            data |= {"background": "transparent", "output_format": "png"}
        files = [("image[]", ("image.png", _png(sent), "image/png"))]
        out = self._image(self._call("images/edits", {"data": data, "files": files}, attempt),
                          "RGBA" if transparent else "RGB")
        return out if aspect_ratio else crop_back(out, padded, box, image.size)

    def vision_json(self, images: list[Image.Image], prompt: str, schema: dict, attempt: int = 0,
                    thinking: str | None = None):
        content = [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(_png(img)).decode()}} for img in images]
        body = {"model": self.text_model,
                "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "answer", "schema": _json_schema(schema)}}}
        if thinking:  # gpt-5 reasoning models: minimal | low | medium | high
            body["reasoning_effort"] = thinking
        resp = self._call("chat/completions", {"json": body}, attempt)
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise OpenAIError(f"OpenAI returned invalid JSON: {text[:300]}") from exc
