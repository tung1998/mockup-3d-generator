"""The setup page's connections: API keys typed there and the Codex CLI's command / sign-in folder / model.

Keys are kept in `<root>/secrets.json` (mode 600, never sent back: only "set" and the last 4 characters). They are
put into this process's environment, where the AI clients read them (fullprint/ai: GEMINI_API_KEY, OPENAI_API_KEY,
FAL_KEY; the agent's Claude runs take ANTHROPIC_API_KEY when its sign-in is "api_key"). A key typed on the page
wins over the server's environment; clearing it goes back to the environment's. The Codex CLI settings become
CODEX_BIN / CODEX_HOME / CODEX_MODEL the same way (empty = the environment's / the CLI's default)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "fal": "FAL_KEY", "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY", "azure": "AZURE_OPENAI_API_KEY", "compat": "OPENAI_COMPAT_API_KEY"}
# addresses (not secret: shown back whole), kept in the same file
URLS = {"azure_endpoint": "AZURE_OPENAI_ENDPOINT", "compat_base_url": "OPENAI_COMPAT_BASE_URL"}
CODEX_ENV = {"command": "CODEX_BIN", "home": "CODEX_HOME", "model": "CODEX_MODEL"}
# the server's own environment before the page changed it: what a cleared field goes back to
_ENV0 = {v: os.environ.get(v) for v in (*KEYS.values(), *URLS.values(), *CODEX_ENV.values())}
FILE = "secrets.json"


def load(root: Path) -> dict:
    f = Path(root) / FILE
    try:
        data = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        data = {}
    return {k: v for k, v in data.items() if (k in KEYS or k in URLS) and isinstance(v, str) and v}


def save(root: Path, updates: dict) -> dict:
    """updates: name -> new key ("" or None clears the saved one). Unknown names are refused."""
    bad = [k for k in updates or {} if k not in KEYS and k not in URLS]
    if bad:
        raise ValueError(f"secrets: {', '.join([*KEYS, *URLS])}")
    data = load(root)
    for k, v in (updates or {}).items():
        v = (v or "").strip()
        if any(c.isspace() for c in v) or len(v) > 500:
            raise ValueError(f"secrets.{k}: one key, no spaces")
        if k in URLS and v and not v.startswith(("http://", "https://")):
            raise ValueError(f"secrets.{k}: an address starting with http:// or https://")
        if v:
            data[k] = v
        else:
            data.pop(k, None)
    f = Path(root) / FILE
    f.write_text(json.dumps(data, indent=2))
    f.chmod(0o600)
    return data


def _set(name: str, value: str | None) -> None:
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)


def apply(root: Path, settings: dict) -> None:
    """The saved keys and the Codex CLI settings into this process's environment."""
    saved = load(root)
    for k, env in (*KEYS.items(), *URLS.items()):
        _set(env, saved.get(k) or _ENV0[env])
    for k, env in CODEX_ENV.items():
        v = str(settings.get("codex", {}).get(k) or "").strip()
        _set(env, str(Path(v).expanduser()) if v and k == "home" else v or _ENV0[env])


def public(root: Path) -> dict:
    """name -> {set, source: page | env | None, hint: last 4 characters}: what the page may show of each key."""
    saved = load(root)
    out = {}
    for k, env in KEYS.items():
        v = saved.get(k) or _ENV0[env]
        out[k] = {"set": bool(v), "source": "page" if saved.get(k) else "env" if v else None,
                  "hint": f"…{v[-4:]}" if v and len(v) > 8 else ""}
    for k, env in URLS.items():
        v = saved.get(k) or _ENV0[env]
        out[k] = {"set": bool(v), "source": "page" if saved.get(k) else "env" if v else None, "value": v or ""}
    return out


def codex_status() -> dict:
    """The Codex CLI as the environment now says: path, version, sign-in (`codex login status`)."""
    import shutil

    from fullprint.ai.codex import codex_home
    cmd = os.environ.get("CODEX_BIN", "codex")
    path = shutil.which(cmd)
    out = {"path": path, "version": None, "logged_in": None, "login": "", "home": str(codex_home()),
           "model": os.environ.get("CODEX_MODEL", "")}
    if not path:
        return out
    try:
        out["version"] = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
        p = subprocess.run([path, "login", "status"], capture_output=True, text=True, timeout=20)
        text = (p.stdout + p.stderr).strip()
        out["login"] = text.splitlines()[-1] if text else ""
        out["logged_in"] = p.returncode == 0 and "not logged in" not in text.lower()
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def plain_error(err: str) -> str:
    """A model-list error in words the setup page's reader can act on (the raw text after it, cut short)."""
    low = err.lower()
    if "is not set" in low:
        why = "Chưa có key / địa chỉ: dán vào ô rồi bấm Thử kết nối."
    elif "connectionerror" in low or "connection refused" in low or "name or service" in low or "nodename" in low:
        why = "Không kết nối được tới máy chủ: kiểm tra địa chỉ và máy chủ có đang chạy không."
    elif "timeout" in low:
        why = "Máy chủ không trả lời kịp: thử lại sau."
    elif any(c in err for c in ("401", "403")) or "unauthorized" in low or "invalid api key" in low:
        why = "Key sai, hết hạn hoặc không có quyền."
    elif "402" in err or "insufficient" in low or "credit" in low or "quota" in low:
        why = "Tài khoản hết tiền / hết hạn mức: nạp thêm rồi thử lại."
    elif "404" in err:
        why = "Sai địa chỉ: không thấy API ở đó (địa chỉ máy chủ tương thích phải có /v1)."
    else:
        return err[:200]
    return f"{why} ({err[:90]})"


def test(name: str) -> dict:
    """Try one connection without generating anything (free): the image providers list their models, Anthropic
    lists its models, the CLIs report their sign-in. {ok, detail}."""
    import requests

    from fullprint.ai import models
    if name in ("gemini", "openai", "fal", "openrouter", "azure", "compat"):
        r = models.image_models(name, refresh=True)
        if r["error"]:
            return {"ok": False, "detail": plain_error(r["error"])}
        return {"ok": True, "detail": f"{len(r['models'])} model ảnh: {', '.join(r['models'][:6])}"}
    if name == "anthropic":
        key = os.environ.get(KEYS["anthropic"])
        if not key:
            return {"ok": False, "detail": "chưa có ANTHROPIC_API_KEY"}
        try:
            resp = requests.get("https://api.anthropic.com/v1/models", timeout=20,
                                headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        except requests.RequestException as exc:
            return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        if not resp.ok:
            return {"ok": False, "detail": f"{resp.status_code}: {resp.text[:200]}"}
        ids = [m.get("id") for m in resp.json().get("data", [])]
        return {"ok": True, "detail": f"{len(ids)} model: {', '.join(ids[:5])}"}
    if name == "codex":
        s = codex_status()
        if not s["path"]:
            return {"ok": False, "detail": f"không tìm thấy lệnh {os.environ.get('CODEX_BIN', 'codex')}"}
        return {"ok": bool(s["logged_in"]), "detail": f"{s['version']} · {s['login'] or 'chưa đăng nhập'} · {s['home']}"}
    raise ValueError(f"test: {', '.join([*KEYS, 'codex', 'claude'])}")
