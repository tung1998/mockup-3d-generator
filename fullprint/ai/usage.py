"""Token usage of every AI call, and what it cost (estimate from data/prices.json, USD per 1M tokens).

A call answered from the local cache is listed with its tokens but costs 0: no request was billed."""
import json
import os
from pathlib import Path

PRICES_PATH = Path(__file__).parent.parent / "data" / "prices.json"
FIELDS = ("input", "output", "thinking", "image_output")


def load_prices(path: Path = PRICES_PATH) -> dict:
    """No price file (not carried over from mockup-generate): no model has a price, costs show as unknown."""
    data = json.loads(Path(path).read_text()) if Path(path).is_file() else {"models": {}, "usd_vnd": 25000}
    data.setdefault("models", {})
    if os.environ.get("MOCKGEN_USD_VND"):
        data["usd_vnd"] = float(os.environ["MOCKGEN_USD_VND"])
    return data


def from_gemini(resp: dict) -> dict:
    meta = resp.get("usageMetadata") or {}
    image = sum(d.get("tokenCount", 0) for d in meta.get("candidatesTokensDetails") or []
                if d.get("modality") == "IMAGE")
    return {"input": meta.get("promptTokenCount", 0), "output": meta.get("candidatesTokenCount", 0),
            "thinking": meta.get("thoughtsTokenCount", 0), "image_output": image}


def from_openai(resp: dict, endpoint: str) -> dict:
    usage = resp.get("usage") or {}
    if endpoint.startswith("images/"):  # gpt-image: output tokens are the image
        out = usage.get("output_tokens", 0)
        return {"input": usage.get("input_tokens", 0), "output": out, "thinking": 0, "image_output": out,
                "image_input": (usage.get("input_tokens_details") or {}).get("image_tokens", 0)}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0) - reasoning,
            "thinking": reasoning, "image_output": 0}


def cost_usd(rec: dict, prices: dict) -> float | None:
    """None when the model has no price in prices.json."""
    if rec.get("cached"):
        return 0.0
    p = prices["models"].get(rec["model"])
    if p is None:
        return None
    if "per_image" in p:  # fal bills each image, not tokens
        return rec.get("images", 0) * p["per_image"]
    image_in = rec.get("image_input", 0)
    text_out = rec["output"] - rec["image_output"] + rec["thinking"]  # thinking is billed as output
    usd = ((rec["input"] - image_in) * p["input"] + image_in * p.get("image_input", p["input"])
           + text_out * p["output"] + rec["image_output"] * p.get("image_output", p["output"]))
    return usd / 1e6


def record(provider: str, model: str, endpoint: str, tokens: dict, cached: bool, prices: dict) -> dict:
    rec = {"provider": provider, "model": model, "endpoint": endpoint, "cached": cached, **tokens}
    rec["cost_usd"] = cost_usd(rec, prices)
    return rec


def summarize(records: list[dict], prices: dict) -> dict:
    out = {"calls": len(records), "cached": sum(r["cached"] for r in records),
           **{k: sum(r.get(k, 0) for r in records) for k in FIELDS}}
    costs = [r["cost_usd"] for r in records]
    out["cost_usd"] = None if any(c is None for c in costs) else round(sum(costs), 6)
    out["cost_vnd"] = None if out["cost_usd"] is None else round(out["cost_usd"] * prices["usd_vnd"])
    out["models"] = sorted({r["model"] for r in records})
    return out
