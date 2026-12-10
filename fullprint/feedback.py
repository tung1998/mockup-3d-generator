"""What the agents found missing while building or fixing a mockup, one row each: a tool they needed, a check that
disagreed with what they saw, a harness step that undid their edit, a rule the prompt / skill lacks.

Stored in <root>/agent_feedback.json as a list of rows {id, kind, text, template, piece, where, evidence, status,
resolution, votes, sources, created, updated}. Agents add rows with the MCP tool `agent_feedback` instead of ending a
run with "do you want me to change the code?"; the person (or the session that improves the tools) reads the open
rows, grouped by kind, fixes the most voted ones and closes them with a resolution. A row whose text repeats an open
one of the same kind is a vote on it, not a new row (the same wish came back from a dozen chats on 2026-12-07)."""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path

FILE = "agent_feedback.json"
MAX_TEXT = 800
KINDS = {
    "tool": "a tool to see / measure / edit something the agent could not",
    "check": "a check (scores, aop_issues, grid_check) flags what the agent sees is right, or misses what is wrong",
    "harness": "labels_apply / a harness step undoes or spoils an edit",
    "grid": "the machine's lattice (grid_auto) is wrong in a way no grid_edit op fixes",
    "prompt": "the image model (Codex) keeps drawing a mistake the prompt rules do not stop",
    "skill": "the skill / rules.md is unclear, wrong or missing a step",
    "other": "anything else",
}
STATUSES = ("open", "done", "wontfix")

_lock = threading.Lock()


class FeedbackError(ValueError):
    pass


def _path(root: Path) -> Path:
    return Path(root) / FILE


def load(root: Path) -> list[dict]:
    try:
        rows = json.loads(_path(root).read_text())
        return rows if isinstance(rows, list) else []
    except (OSError, ValueError):
        return []


def _save(root: Path, rows: list[dict]) -> None:
    f = _path(root)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    tmp.replace(f)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[\w`]+", text.lower()) if len(w) > 2}


SAME = 0.6  # share of shared words (of the shorter text) above which two rows of one kind are one wish


def _same(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= SAME


def add(root: Path, kind: str, text: str, template: str = "", piece: str = "", where=None, evidence: str = "",
        source: str = "") -> dict:
    kind = (kind or "").strip()
    if kind not in KINDS:
        raise FeedbackError(f"kind: one of {', '.join(KINDS)}")
    text = (text or "").strip()
    if len(text) < 15:
        raise FeedbackError("text: say what is missing / wrong and what would help (one or two sentences)")
    now = time.time()
    with _lock:
        rows = load(root)
        for r in rows:
            if r.get("status") == "open" and r.get("kind") == kind and _same(r.get("text", ""), text):
                r["votes"] = int(r.get("votes", 1)) + 1
                seen = r.setdefault("sources", [])
                item = {"template": template, "piece": piece, "where": where, "evidence": evidence[:MAX_TEXT],
                        "at": now}
                seen.append(item)
                r["sources"] = seen[-20:]
                r["updated"] = now
                _save(root, rows)
                return {**r, "merged": True}
        row = {"id": uuid.uuid4().hex[:10], "kind": kind, "text": text[:MAX_TEXT], "template": template,
               "piece": piece, "where": where, "evidence": (evidence or "")[:MAX_TEXT], "source": source[:80],
               "status": "open", "resolution": "", "votes": 1, "sources": [], "created": now, "updated": now}
        rows.append(row)
        _save(root, rows)
        return row


def update(root: Path, rid: str, status: str | None = None, resolution: str | None = None) -> dict:
    if status is not None and status not in STATUSES:
        raise FeedbackError(f"status: one of {', '.join(STATUSES)}")
    with _lock:
        rows = load(root)
        for r in rows:
            if r.get("id") == rid:
                if status is not None:
                    r["status"] = status
                if resolution is not None:
                    r["resolution"] = resolution.strip()[:MAX_TEXT]
                r["updated"] = time.time()
                _save(root, rows)
                return r
    raise FeedbackError(f"no feedback row {rid}")


BRIEF_ROWS, BRIEF_TEXT = 30, 220  # an agent's listing: the most voted rows, each cut short


def listing(root: Path, status: str | None = "open", kind: str | None = None, brief: bool = False) -> dict:
    """Rows, most voted first. `brief` (the agents' MCP listing): only the BRIEF_ROWS most voted, each {id, kind,
    votes, status, text cut to BRIEF_TEXT} - the full list ran to 1.6k lines and agents stopped reading it (round 30),
    so a wish already open was filed again instead of voted."""
    rows = [r for r in load(root) if (not status or r.get("status") == status) and (not kind or r.get("kind") == kind)]
    rows.sort(key=lambda r: (-int(r.get("votes", 1)), -float(r.get("updated", 0))))
    if brief:
        short = [{"id": r.get("id"), "kind": r.get("kind"), "votes": r.get("votes", 1), "status": r.get("status"),
                  "text": (r.get("text") or "")[:BRIEF_TEXT]} for r in rows[:BRIEF_ROWS]]
        return {"rows": short, "total": len(rows), "shown": len(short), "kinds": KINDS}
    return {"rows": rows, "kinds": KINDS, "statuses": list(STATUSES)}
