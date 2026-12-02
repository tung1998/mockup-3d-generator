"""Gemini client mirroring backend-apis GeminiImageProvider / Gemini service
(app/Services/AiImage/Providers/GeminiImageProvider.php, config/ai-image.php)."""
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

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
IMAGE_MODEL = "gemini-3-pro-image"
TEXT_MODEL = "gemini-3.8-flash"
IMAGE_SIZE = "2K"
ASPECT_RATIOS = {r: int(r.split(":")[0]) / int(r.split(":")[1])  # the shapes imageConfig accepts
                 for r in ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")}
Transport = Callable[[str, dict], dict]


class GeminiError(RuntimeError):
    pass


def _inline(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}


def _parts(resp: dict) -> list[dict]:
    return [
        part
        for cand in resp.get("candidates", [])
        for part in cand.get("content", {}).get("parts", [])
        if not part.get("thought")
    ]


class GeminiClient:
    def __init__(self, api_key=None, transport: Transport | None = None, cache_dir: Path | None = None,
                 image_model: str = IMAGE_MODEL, text_model: str = TEXT_MODEL, timeout: int = 180,
                 image_size: str = IMAGE_SIZE):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.transport = transport or self._http
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.image_model = image_model
        self.image_size = image_size  # output resolution of every photo edit: 1K | 2K | 4K
        self.text_model = text_model
        self.timeout = timeout
        self.usage: list[dict] = []  # one record per call, read by the pipeline per step
        self._prices = usage.load_prices()

    def _http(self, url: str, payload: dict) -> dict:
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is not set")
        for attempt in range(3):
            r = requests.post(url, json=payload, headers={"X-Goog-Api-Key": self.api_key}, timeout=self.timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if not r.ok:
                raise GeminiError(f"Gemini {r.status_code}: {r.text[:500]}")
            return r.json()
        raise GeminiError("unreachable")

    def _call(self, model: str, payload: dict, attempt: int = 0) -> dict:
        """`attempt` only salts the cache key, so a retry is a real new request, not the cached bad answer."""
        url = f"{BASE_URL}/models/{model}:generateContent"
        cache_file = None
        if self.cache_dir:
            key = hashlib.sha256(f"{model}|{attempt}|{json.dumps(payload, sort_keys=True)}".encode()).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                resp = json.loads(cache_file.read_text())
                self._log(model, resp, cached=True)
                return resp
        # store=false: since 2026-10-26 new paid projects log every request by default; seller photos stay out.
        # Added after the cache key so earlier cached answers still hit.
        resp = self.transport(url, {**payload, "store": False})
        if cache_file:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(resp))
        self._log(model, resp, cached=False)
        return resp

    def _log(self, model: str, resp: dict, cached: bool) -> None:
        self.usage.append(usage.record("gemini", model, "generateContent", usage.from_gemini(resp), cached,
                                       self._prices))

    def _image(self, resp: dict) -> Image.Image:
        texts = []
        for part in _parts(resp):
            data = part.get("inlineData") or part.get("inline_data")
            if data and data.get("data"):
                return Image.open(io.BytesIO(base64.b64decode(data["data"]))).convert("RGB")
            if part.get("text"):
                texts.append(part["text"])
        reason = (resp.get("candidates") or [{}])[0].get("finishReason")
        blocked = (resp.get("promptFeedback") or {}).get("blockReason")  # the prompt refused: no candidates at all
        raise GeminiError(f"no image in Gemini response (finishReason={reason}"
                          + (f", blockReason={blocked}" if blocked else "") + f"): {' '.join(texts)[:300]}")

    def _image_config(self, aspect_ratio: str, image_size: str) -> dict:
        return {"responseModalities": ["TEXT", "IMAGE"],
                "imageConfig": {"aspectRatio": aspect_ratio, "imageSize": image_size}}

    def generate_image(self, prompt: str, aspect_ratio: str = "4:5", image_size: str | None = None,
                       attempt: int = 0) -> Image.Image:
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": self._image_config(aspect_ratio, image_size or self.image_size)}
        return self._image(self._call(self.image_model, payload, attempt))

    def edit_image(self, image: Image.Image, prompt: str, image_size: str | None = None, attempt: int = 0,
                   aspect_ratio: str | None = None, **_) -> Image.Image:
        """Output at the allowed aspect ratio nearest the photo (`closest_shape`), cropped back to it.
        `aspect_ratio`: the photo goes as it is and the model draws a new frame of that shape (source.reframe)."""
        ratio = aspect_ratio or closest_shape(image, ASPECT_RATIOS)
        padded, box = (image, None) if aspect_ratio else pad_to(image, ASPECT_RATIOS[ratio])
        payload = {"contents": [{"role": "user", "parts": [_inline(padded), {"text": prompt}]}],
                   "generationConfig": self._image_config(ratio, image_size or self.image_size)}
        out = self._image(self._call(self.image_model, payload, attempt))
        return out if aspect_ratio else crop_back(out, padded, box, image.size)

    def vision_json(self, images: list[Image.Image], prompt: str, schema: dict, attempt: int = 0,
                    thinking: str | None = None):
        """`thinking` = "minimal" | "low" | "medium" | "high" caps the reasoning (Gemini 3 defaults to high:
        ~14k billed thinking tokens on a "trace this edge" question that needs none)."""
        payload = {"contents": [{"role": "user", "parts": [*map(_inline, images), {"text": prompt}]}],
                   "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema}}
        if thinking:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking}
        text = "".join(p.get("text", "") for p in _parts(self._call(self.text_model, payload, attempt)))
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise GeminiError(f"Gemini returned invalid JSON: {text[:300]}") from exc
