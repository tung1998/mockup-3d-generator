"""The detail page's chat: the person asks for a fix in words (and circles spots on the photo), the agent of the setup
page (Claude Code CLI or Codex CLI) does it with the fullprint MCP tools, following the skill fullprint-edit.

One conversation per template in `chat.json` ({messages: [...], session}): a user message {id, role: user, text,
marks: [mark ids], step, t}; the agent's answer {id, role: agent, status: running|done|failed|stopped, text,
steps: [tool names as they run], s, cost_usd}. The circles are the person's marks (marks.json, the tool user_marks)
tagged with the message id, so the agent reads them zoomed and closes each with mark_done.

Claude keeps its session (`--resume`), so it remembers the tools' answers of the earlier turns; Codex runs are
ephemeral: they get the last turns of the conversation as text. Runs stream their events (claude stream-json,
codex --json): each tool call shows in the chat while it runs."""
from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

from fullprint import agent

FILE = "chat.json"
HISTORY = 8  # earlier messages given to a run with no session (Codex, or a lost Claude session)
_procs: dict[str, subprocess.Popen] = {}  # template id -> the running agent process (stop)
_busy: set[str] = set()  # templates whose agent is answering (from the message to the end of the run)
_lock = threading.Lock()

PROMPT = """Use the skill fullprint-edit. Template id: {tid}.
The person writes to you in the chat of the app's detail page; they are looking at step "{step}" ({step_vi}).
Answer in Vietnamese, short: what you changed, the scores before -> after, what is left. Do what they ask and only
that; ask back (and change nothing) when the ask is unclear or would undo one of their decisions in the skill's rules.
When the message asks for no concrete fix (a greeting, "xem giúp", "còn lỗi gì"), do not just ask what they need:
look first (`scores`, and `user_marks` when they have open notes) and answer with the list of open problems -
their open notes first, then every score / piece under 90 with its worst defect - and ask whether to fix them now.
Also, whatever the message, never leave their open notes unmentioned: fix the ones the message is about, list the
others at the end of your answer and ask whether to fix them too.
{marks}{open_marks}{history}
Their message:
{text}"""

STEP_VI = {"white": "bước 1, ảnh trắng", "split": "bước 2, tách mảnh", "grid": "bước 3, ghép lưới",
           "design": "bước 4, thiết kế"}


QUIET = {FILE, "chat.tmp", "agent", "agent.json"}  # the chat's own files: not a change of the mockup


def fingerprint(d: Path) -> tuple:
    """What the mockup is now (its files' names, sizes, times; not the chat's own): the answer says whether the
    agent changed it, so the app reloads the step only then."""
    out = []
    for f in sorted(Path(d).iterdir()):
        if f.name in QUIET:
            continue
        try:
            st = f.stat()
        except OSError:
            continue
        out.append((f.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


def path(d: Path) -> Path:
    return Path(d) / FILE


def load(d: Path) -> dict:
    f = path(d)
    try:
        data = json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        data = {}
    data.setdefault("messages", [])
    data.setdefault("session", None)
    return data


def save(d: Path, data: dict) -> None:
    tmp = path(d).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path(d))


def running(tid: str) -> bool:
    with _lock:
        return tid in _busy


def view(svc, tid: str) -> dict:
    """The conversation; an answer left "running" by a server that stopped is marked failed."""
    d = svc._dir(tid)
    data = load(d)
    if not running(tid) and any(m.get("status") == "running" for m in data["messages"]):
        with svc._edit_lock(tid):
            data = load(d)
            for m in data["messages"]:
                if m.get("status") == "running":
                    m.update(status="failed", text=m.get("text") or "server đã khởi động lại giữa chừng")
            save(d, data)
    return {**data, "running": running(tid)}


def _history(messages: list[dict]) -> str:
    past = [m for m in messages if m.get("status") != "running"][-HISTORY:]
    if not past:
        return ""
    lines = [f"{'Person' if m['role'] == 'user' else 'You'}: {(m.get('text') or '')[:1500]}" for m in past]
    return "\nThe conversation so far (oldest first):\n" + "\n".join(lines) + "\n"


def _mark_line(m: dict) -> str:
    return f"{m['id']} {m['box']}" + (f" '{m['note']}'" if m.get("note") else "")


def build_prompt(tid: str, text: str, step: str, marks: list[dict], history: str,
                 open_marks: list[dict] | None = None) -> str:
    """`marks`: circled with this message; `open_marks`: the person's earlier notes still open (not done)."""
    om = ""
    if open_marks:
        om = (f"\nThey also have {len(open_marks)} earlier open note(s) (circled before, not fixed yet): "
              + ", ".join(_mark_line(m) for m in open_marks) + ". Look at them with user_marks.\n")
    mk = ""
    if marks:
        mk = (f"\nWith this message they circled {len(marks)} spot(s) on the photo (their marks "
              + ", ".join(_mark_line(m) for m in marks)
              + "): look at them first with user_marks, fix them, and close each with mark_done and a short reply.\n")
    return PROMPT.format(tid=tid, step=step or "?", step_vi=STEP_VI.get(step, "?"), marks=mk, open_marks=om,
                         history=history, text=text.strip())


def _claude_args(settings: dict, prompt: str, session: str | None) -> list[str]:
    cmd = agent.claude_cmd(settings, prompt, settings["agent"]["model"])
    i = cmd.index("--output-format")
    cmd[i + 1] = "stream-json"
    cmd.insert(i + 2, "--verbose")
    if session:
        cmd += ["--resume", session]
    return cmd


def _claude_event(ev: dict, out: dict) -> str | None:
    """One stream-json line: the tool it starts (returned), the session, the final answer (into `out`)."""
    t = ev.get("type")
    if t == "system" and ev.get("session_id"):
        out["session"] = ev["session_id"]
    elif t == "assistant":
        for c in (ev.get("message") or {}).get("content") or []:
            if c.get("type") == "tool_use":
                return str(c.get("name", "")).removeprefix("mcp__fullprint__")
    elif t == "result":
        out.update(text=ev.get("result") or "", error=bool(ev.get("is_error")), cost=ev.get("total_cost_usd"),
                   session=ev.get("session_id") or out.get("session"))
    return None


def _codex_event(ev: dict, out: dict) -> str | None:
    item = ev.get("item") or {}
    if ev.get("type") == "item.started" and item.get("type") == "mcp_tool_call":
        return str(item.get("tool", ""))
    if ev.get("type") == "item.completed" and item.get("type") == "agent_message":
        out["text"] = item.get("text") or ""
    if ev.get("type") in ("turn.failed", "error"):
        out["error"] = True
        out["text"] = ((ev.get("error") or {}).get("message") or ev.get("message") or "lỗi").strip()
    return None


class ChatRun:
    """One answer: runs the agent, streams its tool calls into the agent message of chat.json."""

    def __init__(self, svc, tid: str, settings: dict, msg_id: str, prompt: str, session: str | None):
        self.svc, self.tid, self.s, self.msg_id, self.prompt, self.session = svc, tid, settings, msg_id, prompt, session
        self.d = svc._dir(tid)

    def _update(self, **kw) -> None:
        with self.svc._edit_lock(self.tid):
            data = load(self.d)
            m = next((x for x in data["messages"] if x["id"] == self.msg_id), None)
            if m is None:
                return
            if "step" in kw:
                m.setdefault("steps", []).append(kw.pop("step"))
            session = kw.pop("session", None)
            if session:
                data["session"] = session
            m.update(kw)
            save(self.d, data)

    def __call__(self, job_id: str) -> dict:
        try:
            return self._run()
        finally:
            with _lock:
                _busy.discard(self.tid)

    def _run(self) -> dict:
        codex = self.s["agent"]["runner"] == "codex-cli"
        logs = self.d / "agent" / "chat"
        logs.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        before = fingerprint(self.d)
        if codex:
            last = logs / f"{self.msg_id}.last.txt"
            cmd, stdin, env = agent.codex_cmd(self.s, self.s["codex"].get("model") or "", last), \
                agent.codex_input(self.prompt), None
        else:
            cmd, stdin, env = _claude_args(self.s, self.prompt, self.session), None, agent.claude_env(self.s)
        out: dict = {}
        lines: list[str] = []
        try:
            p = subprocess.Popen(cmd, cwd=agent.REPO, env=env, text=True, stdin=subprocess.PIPE if stdin else
                                 subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            self._update(status="failed", text=f"không chạy được agent: {exc}", s=0)
            raise
        with _lock:
            _procs[self.tid] = p
        timer = threading.Timer(self.s["agent"]["timeout_s"], p.kill)
        timer.start()
        try:
            if stdin:
                p.stdin.write(stdin)
                p.stdin.close()
            for line in p.stdout:
                lines.append(line)
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                tool = (_codex_event if codex else _claude_event)(ev, out)
                if tool:
                    self._update(step=tool)
            err = p.stderr.read()
            code = p.wait()
        finally:
            timer.cancel()
            with _lock:
                _procs.pop(self.tid, None)
        (logs / f"{self.msg_id}.json").write_text(json.dumps(
            {"cmd": cmd[0], "prompt": self.prompt, "code": code, "stdout": "".join(lines)[-40000:],
             "stderr": err[-4000:]}, ensure_ascii=False, indent=1))
        if codex and last.is_file():
            out["text"] = last.read_text().strip() or out.get("text", "")
        stopped = code in (-9, -15) and not out.get("text")
        ok = code == 0 and not out.get("error")
        text = out.get("text") or (err.strip()[-600:] if not ok else "") or ("đã dừng" if stopped else "(không có trả lời)")
        status = "stopped" if stopped else "done" if ok else "failed"
        if not ok and self.session and not codex and "session" in text.lower():
            self._update(session=None)  # a lost session: the next message starts a new one
        self._update(changed=fingerprint(self.d) != before)
        self._update(status=status, text=text[-6000:], s=round(time.time() - t0, 1), cost_usd=out.get("cost"),
                     session=out.get("session") if not codex else None)
        if code != 0 and not stopped and not out.get("text"):
            raise RuntimeError(text[-300:])
        return {"status": status}


def send(svc, tid: str, text: str, step: str = "", marks=None) -> dict:
    """The person's message (with new circles {box, note}); the agent's answer runs as a job."""
    text = str(text or "").strip()
    if not text and not marks:
        raise ValueError("text: the message")
    d = svc._dir(tid)
    s = svc.settings()
    why = agent.runner_ready(s)
    if why:
        raise PermissionError(why)
    with _lock:
        if tid in _busy:
            raise RuntimeError("the agent is still answering the last message")
        _busy.add(tid)
    try:
        return _send(svc, tid, d, s, text, step, marks)
    except BaseException:
        with _lock:
            _busy.discard(tid)
        raise


def _send(svc, tid, d, s, text, step, marks) -> dict:
    msg_id, ans_id = uuid.uuid4().hex[:8], uuid.uuid4().hex[:8]
    made = [svc.mark_add(tid, m.get("box"), m.get("note", ""), chat=msg_id) for m in marks or []]
    with svc._edit_lock(tid):
        data = load(d)
        history = "" if data["session"] and s["agent"]["runner"] == "claude-cli" else _history(data["messages"])
        session = data["session"] if s["agent"]["runner"] == "claude-cli" else None
        data["messages"] += [
            {"id": msg_id, "role": "user", "text": text, "marks": [m["id"] for m in made], "step": step,
             "t": time.time()},
            {"id": ans_id, "role": "agent", "status": "running", "text": "", "steps": [], "t": time.time(),
             "runner": s["agent"]["runner"], "auth": s["agent"]["auth"]}]
        save(d, data)
    new = {m["id"] for m in made}
    try:
        earlier = [m for m in svc.marks(tid, open_only=True) if m["id"] not in new]
    except Exception:  # noqa: BLE001 - no marks file / a broken one: the chat still goes
        earlier = []
    prompt = build_prompt(tid, text or "Sửa các chỗ mình khoanh.", step, made, history, earlier)
    job = svc.submit("chat", ChatRun(svc, tid, s, ans_id, prompt, session), own_thread=True)
    return {"message": msg_id, "answer": ans_id, "job": job["id"], "marks": made}


def stop(tid: str) -> bool:
    with _lock:
        p = _procs.get(tid)
    if p is None:
        return False
    p.kill()
    return True


def clear(svc, tid: str) -> dict:
    d = svc._dir(tid)
    if running(tid):
        raise RuntimeError("the agent is still answering: stop it first")
    with svc._edit_lock(tid):
        save(d, {"messages": [], "session": None})
    return {"cleared": True}
