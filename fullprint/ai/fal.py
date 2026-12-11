"""fal.ai client with the same interface as GeminiClient: one FAL_KEY runs the image models fal hosts (Nano Banana,
Flux Kontext, Seedream, ...) and, through fal's OpenRouter router, a vision LLM for the JSON questions.

Photo edits: POST https://fal.run/<model id> with the photo as a data URI; text-to-image is the same id without
"/edit". fal bills per image, so the usage records count images (prices.json `per_image`)."""
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import requests
from PIL import Image

from fullprint.ai import closest_shape, crop_back, pad_to, usage
from fullprint.ai.gemini import ASPECT_RATIOS, GeminiError
from fullprint.ai.gemini import TEXT_MODEL as GEMINI_TEXT_MODEL
from fullprint.ai.openai import _json_schema

BASE_URL = "https://fal.run"
IMAGE_MODEL = "fal-ai/nano-banana-pro/edit"
# an OpenRouter model id, FAL_TEXT_MODEL overrides; the Gemini provider's own model (gemini-2.5-flash put the
# print area off the garment twice, run 01M5HEBK0QHR70MC246WXKC1S4)
TEXT_MODEL = f"google/{GEMINI_TEXT_MODEL}"
VISION_ENDPOINT = "openrouter/router/openai/v1/chat/completions"
MAX_TOKENS = 32768  # reasoning + answer; billed on what is used (locate took ~6k), a cut-off answer is an error
IMAGE_SIZE = "2K"
LONG_SIDE = {"1K": 1024, "2K": 2048, "4K": 4096}  # the output's long side per quality, for models sized in pixels
# Flux Kontext has no 4:5 / 5:4 (a 422 if sent); Seedream has no aspect_ratio at all, only image_size in pixels
KONTEXT_RATIOS = {r: int(r.split(":")[0]) / int(r.split(":")[1])
                  for r in ("21:9", "16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16", "9:21")}
# Transport(url, payload) -> response json
Transport = Callable[[str, dict], dict]


class FalError(GeminiError):
    """Subclasses GeminiError so the steps' existing `except GeminiError` handles every provider."""


def _data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ratios(model: str) -> dict:
    return KONTEXT_RATIOS if "kontext" in model else ASPECT_RATIOS


def _nearest(ratios: dict, value: float) -> str:
    return min(ratios, key=lambda k: abs(np.log(ratios[k] / value)))


def _pixels(value: float, quality: str) -> dict:
    """Seedream's `image_size` for the width:height `value` at `quality` (other models ignore it)."""
    side = LONG_SIDE.get(quality, LONG_SIDE[IMAGE_SIZE])
    w, h = (side, round(side / value)) if value >= 1 else (round(side * value), side)
    return {"width": w, "height": h}


def generate_model(model: str) -> str:
    """The text-to-image id of an edit model: nano-banana[-pro]/edit -> nano-banana[-pro], seedream/v4/edit ->
    seedream/v4/text-to-image, flux-pro/kontext -> flux-pro/kontext/text-to-image."""
    if model.endswith("/edit"):
        base = model.removesuffix("/edit")
        return f"{base}/text-to-image" if "seedream" in base else base
    if model.endswith("/kontext") or model.endswith("/kontext/max"):
        return f"{model}/text-to-image"
    return model


class FalClient:
    def __init__(self, api_key=None, transport: Transport | None = None, cache_dir: Path | None = None,
                 image_model: str | None = None, text_model: str | None = None, timeout: int = 300,
                 image_size: str = IMAGE_SIZE):
        self.api_key = api_key or os.environ.get("FAL_KEY")
        self.transport = transport or self._http
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.image_model = image_model or os.environ.get("FAL_IMAGE_MODEL") or IMAGE_MODEL
        self.text_model = text_model or os.environ.get("FAL_TEXT_MODEL") or TEXT_MODEL
        self.image_size = image_size  # `resolution` of every photo edit: 1K | 2K | 4K (models without it ignore it)
        self.timeout = timeout
        self.usage: list[dict] = []  # one record per call, read by the pipeline per step
        self._prices = usage.load_prices()

    def _http(self, url: str, payload: dict) -> dict:
        if not self.api_key:
            raise FalError("FAL_KEY is not set")
        for attempt in range(3):
            r = requests.post(url, json=payload, headers={"Authorization": f"Key {self.api_key}"},
                              timeout=self.timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if not r.ok:
                raise FalError(f"fal {r.status_code}: {r.text[:500]}")
            return self._inline_images(r.json())
        raise FalError("unreachable")

    def _inline_images(self, resp: dict) -> dict:
        """fal answers with CDN links that expire: keep the bytes, so the cache still has the image later."""
        for item in resp.get("images") or []:
            if item.get("url", "").startswith("http"):
                r = requests.get(item["url"], timeout=self.timeout)
                if not r.ok:
                    raise FalError(f"fal image download {r.status_code}: {item['url']}")
                item["url"] = "data:image/png;base64," + base64.b64encode(r.content).decode()
        return resp

    def _call(self, model: str, payload: dict, attempt: int = 0) -> dict:
        """`attempt` only salts the cache key, so a retry is a real new request, not the cached bad answer."""
        cache_file = None
        if self.cache_dir:
            key = hashlib.sha256(f"fal|{model}|{attempt}|{json.dumps(payload, sort_keys=True)}".encode()).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                resp = json.loads(cache_file.read_text())
                self._log(model, payload, resp, cached=True)
                return resp
        resp = self.transport(f"{BASE_URL}/{model}", payload)
        if cache_file:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(resp))
        self._log(model, payload, resp, cached=False)
        return resp

    def _log(self, model: str, payload: dict, resp: dict, cached: bool) -> None:
        if model == VISION_ENDPOINT:  # the router reports its own cost
            u = resp.get("usage") or {}
            tokens = {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0),
                      "thinking": 0, "image_output": 0}
            rec = usage.record("fal", payload.get("model", "?"), model, tokens, cached, self._prices)
            if not cached and u.get("cost") is not None:
                rec["cost_usd"] = float(u["cost"])
        else:
            tokens = {"input": 0, "output": 0, "thinking": 0, "image_output": 0,
                      "images": len(resp.get("images") or [])}
            rec = usage.record("fal", model, model, tokens, cached, self._prices)
        self.usage.append(rec)

    def _image(self, resp: dict) -> Image.Image:
        for item in resp.get("images") or []:
            url = item.get("url", "")
            if url.startswith("data:"):
                return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        raise FalError(f"no image in fal response: {json.dumps(resp)[:300]}")

    def generate_image(self, prompt: str, aspect_ratio: str = "4:5", image_size: str | None = None,
                       attempt: int = 0, **_) -> Image.Image:
        model = generate_model(self.image_model)
        a, b = (int(v) for v in aspect_ratio.split(":"))
        ratios, quality = _ratios(model), image_size or self.image_size
        payload = {"prompt": prompt, "num_images": 1, "aspect_ratio": _nearest(ratios, a / b), "resolution": quality,
                   "image_size": _pixels(a / b, quality), "output_format": "png", "sync_mode": True}
        return self._image(self._call(model, payload, attempt))

    def edit_image(self, image: Image.Image, prompt: str, image_size: str | None = None, attempt: int = 0,
                   aspect_ratio: str | None = None, **_) -> Image.Image:
        """Output at the allowed aspect ratio nearest the photo (`closest_shape`), cropped back to it. The photo goes
        as `image_urls` (Nano Banana, Seedream) and `image_url` (Flux Kontext), the shape as `aspect_ratio` and as
        `image_size` (Seedream): each model reads its own fields and ignores the others. `aspect_ratio` (one of the
        model's): the photo goes as it is and the model draws a new frame of that shape (source.reframe)."""
        ratios, quality = _ratios(self.image_model), image_size or self.image_size
        ratio = aspect_ratio or closest_shape(image, ratios)
        padded, box = (image, None) if aspect_ratio else pad_to(image, ratios[ratio])
        uri = _data_uri(padded)
        payload = {"prompt": prompt, "image_urls": [uri], "image_url": uri, "num_images": 1, "aspect_ratio": ratio,
                   "resolution": quality, "image_size": _pixels(ratios[ratio], quality), "output_format": "png",
                   "sync_mode": True}
        out = self._image(self._call(self.image_model, payload, attempt))
        return out if aspect_ratio else crop_back(out, padded, box, image.size)

    def edit_images(self, images: list[Image.Image], prompt: str, image_size: str | None = None, attempt: int = 0,
                    **_) -> Image.Image:
        """Several input pictures (step 3's reference: the white photo + the numbered template), the first one is
        edited: the output takes its shape and is cropped back to it. Nano Banana and Seedream read `image_urls`;
        Flux Kontext takes one picture only."""
        if not images:
            raise FalError("edit_images: no picture")
        if "kontext" in self.image_model:
            raise FalError(f"{self.image_model} takes one picture: pick nano-banana / seedream on the setup page")
        first = images[0]
        ratios, quality = _ratios(self.image_model), image_size or self.image_size
        ratio = closest_shape(first, ratios)
        padded, box = pad_to(first, ratios[ratio])
        payload = {"prompt": prompt, "image_urls": [_data_uri(padded)] + [_data_uri(im) for im in images[1:]],
                   "num_images": 1, "aspect_ratio": ratio, "resolution": quality,
                   "image_size": _pixels(ratios[ratio], quality), "output_format": "png", "sync_mode": True}
        out = self._image(self._call(self.image_model, payload, attempt))
        return crop_back(out, padded, box, first.size)

    def vision_json(self, images: list[Image.Image], prompt: str, schema: dict, attempt: int = 0,
                    thinking: str | None = None):
        """The router's OpenAI-compatible chat endpoint with a `json_schema` response_format: `content` is the JSON
        alone, the reasoning comes apart in `message.reasoning`. (The plain `router/vision` endpoint has no JSON
        mode: reasoning and JSON shared one string and a cut-off answer was read as one of its inner objects, run
        01M5KDNWCH1FCJKPQ7BE1F3J5J.) Reasoning stays on: Gemini 3 models refuse it off ("Reasoning is mandatory",
        run 01M5HEBK0QHR70MC246WXKC1S4); `thinking` (a level) is its effort."""
        content = [{"type": "image_url", "image_url": {"url": _data_uri(img)}} for img in images]
        payload = {"model": self.text_model,
                   "messages": [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}],
                   "temperature": 0, "max_tokens": MAX_TOKENS,
                   "reasoning": {"effort": thinking} if thinking else {"enabled": True},
                   "response_format": {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": _json_schema(schema)}}}
        choice = (self._call(VISION_ENDPOINT, payload, attempt).get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") == "length":
            raise FalError(f"fal answer cut off at max_tokens={MAX_TOKENS}: {text[:300]}")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise FalError(f"fal returned invalid JSON: {text[:300]}") from exc
