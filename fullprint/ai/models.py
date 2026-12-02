"""Image models each provider's key can use, read from the provider's model list (free: no generation billed).

Gemini: GET /v1beta/models, the generateContent models with "image" or "banana" in their name (Nano Banana models,
e.g. `gemini-nano-banana-2.1`, have no "image" in it). OpenAI: GET /v1/models,
the gpt-image models (dall-e is left out: no edits with input_fidelity). fal: no per-key list, the photo edit
models below (any other fal model id can still be typed). Codex has no list: it draws with its
own image tool, or hands the edits to MOCKGEN_CODEX_IMAGE."""
import math
import os
import re
import time
from typing import Callable

import requests

# Getter(url, headers) -> response json
Getter = Callable[[str, dict], dict]
TTL = 600  # seconds a fetched list is reused
# provider -> (quality levels of its photo edits, cheapest first; the default). Gemini: output resolution,
# OpenAI: gpt-image `quality` (lower = fewer image tokens billed). Codex has none.
QUALITIES = {"gemini": (["1K", "2K", "4K"], "2K"), "openai": (["low", "medium", "high"], "high"),
             "fal": (["1K", "2K", "4K"], "2K")}
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,99}$")  # fal ids have slashes: fal-ai/nano-banana/edit
FAL_MODELS = ["fal-ai/bytedance/seedream/v4/edit", "fal-ai/flux-pro/kontext", "fal-ai/nano-banana-pro/edit",
              "fal-ai/nano-banana/edit"]


ASPECT_DEFAULT = "4:5"  # width:height of a photo generated from a prompt when none is picked


def aspect_ratios(provider: str, model: str | None = None) -> list[str]:
    """The width:height shapes a photo generated from a prompt can take with `provider`'s image `model` (None:
    its default), tallest first. Codex draws with its own tool: no shape to pick."""
    from fullprint.ai.gemini import ASPECT_RATIOS
    if provider == "openai":
        from fullprint.ai.openai import SIZES
        ratios = [_ratio(w, h) for w, h in SIZES]
    elif provider == "fal":
        from fullprint.ai.fal import _ratios
        ratios = list(_ratios(model or default_model("fal")))
    else:
        ratios = list(ASPECT_RATIOS) if provider == "gemini" else []
    return sorted(ratios, key=_value)


def default_aspect_ratio(ratios: list[str]) -> str | None:
    """ASPECT_DEFAULT, else the shape nearest it (Flux Kontext has no 4:5)."""
    if not ratios or ASPECT_DEFAULT in ratios:
        return ASPECT_DEFAULT if ratios else None
    return min(ratios, key=lambda r: abs(math.log(_value(r) / _value(ASPECT_DEFAULT))))


def _value(ratio: str) -> float:
    w, h = ratio.split(":")
    return int(w) / int(h)


def _ratio(w: int, h: int) -> str:
    g = math.gcd(w, h)
    return f"{w // g}:{h // g}"


def valid_model(name: str) -> bool:
    return bool(MODEL_NAME.match(name)) and ".." not in name and "//" not in name


def _get(url: str, headers: dict) -> dict:
    r = requests.get(url, headers=headers, timeout=20)
    if not r.ok:
        raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
    return r.json()


def _gemini(getter: Getter) -> list[str]:
    from fullprint.ai.gemini import BASE_URL
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    names, token = [], ""
    while True:
        resp = getter(f"{BASE_URL}/models?pageSize=1000" + (f"&pageToken={token}" if token else ""),
                      {"X-Goog-Api-Key": key})
        for m in resp.get("models", []):
            name = m.get("name", "").removeprefix("models/")
            if ("image" in name or "banana" in name) and "generateContent" in m.get("supportedGenerationMethods", []):
                names.append(name)
        token = resp.get("nextPageToken")
        if not token:
            return sorted(names)


def _openai(getter: Getter) -> list[str]:
    from fullprint.ai.openai import BASE_URL
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    resp = getter(f"{BASE_URL}/models", {"Authorization": f"Bearer {key}"})
    return sorted(m["id"] for m in resp.get("data", []) if m.get("id", "").startswith("gpt-image"))


def _fal(getter: Getter) -> list[str]:
    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY is not set")
    return FAL_MODELS


def default_model(provider: str) -> str | None:
    if provider == "gemini":
        from fullprint.ai.gemini import IMAGE_MODEL
        return IMAGE_MODEL
    if provider == "openai":
        from fullprint.ai.openai import IMAGE_MODEL
        return os.environ.get("OPENAI_IMAGE_MODEL") or IMAGE_MODEL
    if provider == "fal":
        from fullprint.ai.fal import IMAGE_MODEL
        return os.environ.get("FAL_IMAGE_MODEL") or IMAGE_MODEL
    return None


_cache: dict[str, tuple[float, dict]] = {}


def image_models(provider: str, getter: Getter | None = None, refresh: bool = False) -> dict:
    """{"default": model the job uses when none is picked, "models": [...], "error": why the list is missing,
    "qualities": quality levels, "default_quality"}."""
    hit = _cache.get(provider)
    if hit and not refresh and time.time() - hit[0] < TTL:
        return hit[1]
    default = default_model(provider)
    levels, level = QUALITIES.get(provider, ([], None))
    out = {"default": default, "models": [], "error": None, "qualities": levels, "default_quality": level}
    fetch = {"gemini": _gemini, "openai": _openai, "fal": _fal}.get(provider)
    if fetch is None:
        out["error"] = "Codex không có danh sách model ảnh (tự vẽ bằng công cụ của nó)"
        return out
    try:
        out["models"] = fetch(getter or _get)
    except Exception as exc:  # network / key / quota: show why, keep the default usable
        out["error"] = f"{type(exc).__name__}: {exc}"
    if not out["error"]:
        _cache[provider] = (time.time(), out)
    return out
