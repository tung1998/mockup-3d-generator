"""AI providers the pipeline can run on; the caller picks one per job (no default, no fallback).

codex = the Codex CLI (ChatGPT sign-in, no API key) for every step; it edits photos with its own image
generation tool, unless MOCKGEN_CODEX_IMAGE=gemini|openai sends the photo edits there."""
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "fal": "FAL_KEY"}
IMAGE_PROVIDERS = tuple(KEYS)
PROVIDERS = (*KEYS, "codex")


def pad_to(img: Image.Image, ratio: float) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Replicate-pad to width/height == ratio; returns the padded image and the original's box in it."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    if w / h > ratio:
        extra = int(round(w / ratio)) - h
        top, left = extra // 2, 0
        arr = cv2.copyMakeBorder(arr, top, extra - top, 0, 0, cv2.BORDER_REPLICATE)
    else:
        extra = int(round(h * ratio)) - w
        top, left = 0, extra // 2
        arr = cv2.copyMakeBorder(arr, 0, 0, left, extra - left, cv2.BORDER_REPLICATE)
    return Image.fromarray(arr), (left, top, left + w, top + h)


def closest_shape(image: Image.Image, ratios: dict):
    """The key of `ratios` (key -> width/height) nearest the image's shape. Every provider edits a photo the
    same way: output at the shape the API allows that is nearest the input, pad the small rest, crop back.
    A wrong shape leaves bands the model fills with new scenery (job 20261014-013057-2812)."""
    return min(ratios, key=lambda k: abs(np.log(ratios[k] * image.height / image.width)))


def crop_back(out: Image.Image, padded: Image.Image, box, size) -> Image.Image:
    """The model's output of `pad_to`'s image, cropped to the original's box and brought to `size`."""
    sx, sy = out.width / padded.width, out.height / padded.height
    crop = out.crop((round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy)))
    return crop.resize(size, Image.LANCZOS)


def available() -> dict[str, bool]:
    """provider -> whether it can run (API key set / Codex CLI installed and signed in)."""
    from fullprint.ai.codex import ready
    return {**{name: bool(os.environ.get(key)) for name, key in KEYS.items()}, "codex": ready()}


def image_provider_for_codex() -> str | None:
    """The provider Codex hands its photo edits to; None = Codex draws them itself (the default)."""
    wanted = os.environ.get("MOCKGEN_CODEX_IMAGE")
    return wanted if wanted in KEYS and os.environ.get(KEYS[wanted]) else None


def make_client(name: str, image_model: str | None = None, image_quality: str | None = None):
    """`image_model`: the photo edit model, `image_quality`: its quality level (see ai/models.py); None = the
    provider's default. Codex ignores both."""
    if name == "openai":
        from fullprint.ai.openai import QUALITY, OpenAIClient
        return OpenAIClient(cache_dir=Path(".cache/openai"), image_model=image_model,
                            quality=image_quality or QUALITY)
    if name == "gemini":
        from fullprint.ai.gemini import IMAGE_MODEL, IMAGE_SIZE, GeminiClient
        return GeminiClient(cache_dir=Path(".cache/gemini"), image_model=image_model or IMAGE_MODEL,
                            image_size=image_quality or IMAGE_SIZE)
    if name == "fal":
        from fullprint.ai.fal import IMAGE_SIZE, FalClient
        return FalClient(cache_dir=Path(".cache/fal"), image_model=image_model, image_size=image_quality or IMAGE_SIZE)
    if name == "codex":  # MOCKGEN_CODEX_IMAGE's client keeps its defaults
        from fullprint.ai.codex import CodexClient
        image = image_provider_for_codex()
        return CodexClient(image_client=make_client(image) if image else None, cache_dir=Path(".cache/codex"))
    raise ValueError(f"unknown AI provider {name!r}, expected one of {PROVIDERS}")
