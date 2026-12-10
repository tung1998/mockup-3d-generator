"""Prompt rules: what earlier pictures got wrong, one row each, appended to the image model's prompt of their part.

Stored in <root>/prompt_rules.json as a list of rows {id, part, text, on, note, source, created, updated}. Every
image-model prompt of the app has a part here (PARTS); its enabled rows are appended as "Mistakes earlier pictures
made" so the next picture avoids them. The app's page #/rules lists, edits, turns off and deletes rows; the agent adds
rows after checking a picture (MCP prompt_rules). The reference picture's old lessons file (gridref_lessons.json) is
taken in once."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

FILE = "prompt_rules.json"
LEGACY_REF = "gridref_lessons.json"
MAX_TEXT = 600

# part -> (name shown in the app, which prompt it goes into)
PARTS = {
    "white": ("1. Ảnh áo trắng", "steps/normalize.py NORMALIZE_PROMPT"),
    "split": ("2. Tô bản đồ mảnh", "layers.py PAINT_PROMPT + ô vẽ lại pixels.TILE_PROMPT"),
    "reference": ("3. Ảnh lưới tham chiếu", "gridref.py REF_PROMPT + layout facts"),
    "seamlines": ("Đường chỉ (seam_lines)", "seamlines.py PROMPT"),
}
HEAD = "\n\nMistakes earlier pictures made, do not repeat them:\n"

_lock = threading.Lock()


class RuleError(ValueError):
    pass


def _path(root: Path) -> Path:
    return Path(root) / FILE


def _row(part: str, text: str, note: str = "", source: str = "", on: bool = True) -> dict:
    now = time.time()
    return {"id": uuid.uuid4().hex[:10], "part": part, "text": text.strip()[:MAX_TEXT], "on": bool(on),
            "note": (note or "").strip()[:MAX_TEXT], "source": (source or "").strip()[:80],
            "created": now, "updated": now}


def load(root: Path) -> list[dict]:
    f = _path(root)
    try:
        rows = json.loads(f.read_text())
        if isinstance(rows, list):
            return rows
    except (OSError, ValueError):
        pass
    rows = []
    try:  # the reference picture's lessons before this store existed
        old = json.loads((Path(root) / LEGACY_REF).read_text())
        rows = [_row("reference", t, source="gridref_lessons.json") for t in old if isinstance(t, str) and t.strip()]
    except (OSError, ValueError):
        pass
    if rows:
        _save(root, rows)
    return rows


def _save(root: Path, rows: list[dict]) -> None:
    f = _path(root)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    tmp.replace(f)


def _check_part(part: str) -> str:
    if part not in PARTS:
        raise RuleError(f"part: {' | '.join(PARTS)}")
    return part


def texts(root: Path, part: str) -> list[str]:
    """The enabled rows' texts of a part, oldest first."""
    return [r["text"] for r in load(root) if r.get("part") == part and r.get("on", True) and r.get("text")]


def suffix(root: Path | None, part: str) -> str:
    """What to append to the part's prompt ("" when it has no enabled row)."""
    if root is None:
        return ""
    t = texts(root, part)
    return HEAD + "\n".join(f"- {x}" for x in t) if t else ""


def add(root: Path, part: str, text: str, note: str = "", source: str = "") -> dict:
    _check_part(part)
    if not text or not text.strip():
        raise RuleError("text is empty")
    with _lock:
        rows = load(root)
        for r in rows:
            if r.get("part") == part and r.get("text") == text.strip()[:MAX_TEXT]:
                return r
        r = _row(part, text, note, source)
        rows.append(r)
        _save(root, rows)
        return r


def update(root: Path, rid: str, patch: dict) -> dict:
    with _lock:
        rows = load(root)
        for r in rows:
            if r.get("id") == rid:
                if "part" in patch:
                    r["part"] = _check_part(str(patch["part"]))
                if "text" in patch:
                    if not str(patch["text"]).strip():
                        raise RuleError("text is empty")
                    r["text"] = str(patch["text"]).strip()[:MAX_TEXT]
                if "note" in patch:
                    r["note"] = str(patch["note"] or "").strip()[:MAX_TEXT]
                if "on" in patch:
                    r["on"] = bool(patch["on"])
                r["updated"] = time.time()
                _save(root, rows)
                return r
    raise RuleError(f"no rule {rid!r}")


def remove(root: Path, rid: str) -> dict:
    with _lock:
        rows = load(root)
        keep = [r for r in rows if r.get("id") != rid]
        if len(keep) == len(rows):
            raise RuleError(f"no rule {rid!r}")
        _save(root, keep)
        return {"removed": rid}
