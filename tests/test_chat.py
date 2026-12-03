"""The detail page's chat (fullprint/chat.py) with stand-ins for the claude / codex CLIs: no AI."""
import json
import os
import stat
import threading

import pytest

from fullprint import agent, chat


class Svc:
    """What chat.send needs of the Service; jobs run at once."""

    def __init__(self, root, settings):
        self.root, self.s, self.made = root, settings, []
        self.lock = threading.Lock()

    def _dir(self, tid):
        d = self.root / "t" / tid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _edit_lock(self, tid):
        return self.lock

    def settings(self):
        return self.s

    def mark_add(self, tid, box, note="", chat=None):
        m = {"id": f"m{len(self.made)}", "box": box, "note": note, "chat": chat, "done": False}
        self.made.append(m)
        return m

    def marks(self, tid, open_only=False):
        return [m for m in self.made if not (open_only and m["done"])]

    def submit(self, kind, fn, own_thread=False):
        fn("job")
        return {"id": "job"}


@pytest.fixture
def keep_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _exe(path, body):
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_chat_with_claude_streams_tools_and_keeps_the_session(tmp_path, monkeypatch):
    fake = _exe(tmp_path / "claude", 'echo "$@" >> "$(dirname "$0")/calls.txt"\n'
                '[ "$1" = "--version" ] && { echo "1.0"; exit 0; }\n'
                '[ "$1" = "auth" ] && { echo \'{"loggedIn": true}\'; exit 0; }\n'
                'echo \'{"type":"system","subtype":"init","session_id":"S1"}\'\n'
                'echo \'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"mcp__fullprint__user_marks"}]}}\'\n'
                'echo \'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"mcp__fullprint__labels_drag"}]}}\'\n'
                'echo \'{"type":"result","result":"Đã sửa nách phải","is_error":false,"session_id":"S1","total_cost_usd":0}\'\n')
    s = agent.load(tmp_path)
    s["agent"]["command"] = str(fake)
    svc = Svc(tmp_path, s)
    r = chat.send(svc, "abc", "nách phải lệch", "split", [{"box": [1, 2, 30, 40], "note": "đây"}])
    data = chat.view(svc, "abc")
    user, ans = data["messages"]
    assert user["marks"] == ["m0"] and svc.made[0]["chat"] == r["message"] and user["step"] == "split"
    assert ans["status"] == "done" and ans["text"] == "Đã sửa nách phải" and ans["steps"] == ["user_marks", "labels_drag"]
    assert data["session"] == "S1" and data["running"] is False
    calls = (tmp_path / "calls.txt").read_text()
    assert "stream-json" in calls and "--resume" not in calls and "m0 [1, 2, 30, 40] 'đây'" in calls
    assert "--append-system-prompt" in calls  # the rules
    chat.send(svc, "abc", "thêm bo cổ", "split")
    assert "--resume S1" in (tmp_path / "calls.txt").read_text().splitlines()[-1]
    assert len(chat.view(svc, "abc")["messages"]) == 4
    chat.clear(svc, "abc")
    assert chat.view(svc, "abc")["messages"] == [] and chat.load(svc._dir("abc"))["session"] is None


def test_chat_with_codex_gets_the_history_as_text(tmp_path, keep_env):
    fake = _exe(tmp_path / "codex", 'd="$(dirname "$0")"\n'
                '[ "$1" = "--version" ] && { echo "codex 1"; exit 0; }\n'
                '[ "$1" = "login" ] && { echo "Logged in using ChatGPT"; exit 0; }\n'
                'cat >> "$d/stdin.txt"\n'
                'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then echo "xong" > "$2"; fi; shift; done\n'
                'echo \'{"type":"item.started","item":{"type":"mcp_tool_call","server":"fullprint","tool":"scores"}}\'\n')
    os.environ["CODEX_BIN"] = str(fake)
    s = agent.load(tmp_path)
    s["agent"]["runner"] = "codex-cli"
    svc = Svc(tmp_path, s)
    chat.send(svc, "abc", "một", "grid")
    chat.send(svc, "abc", "hai", "grid")
    msgs = chat.view(svc, "abc")["messages"]
    assert [m.get("status") for m in msgs] == [None, "done", None, "done"] and msgs[1]["steps"] == ["scores"]
    stdin = (tmp_path / "stdin.txt").read_text()
    assert "Person: một\nYou: xong" in stdin and "# Rules for editing a fullprint mockup" in stdin
    assert "skill fullprint-edit" in stdin


def test_chat_refuses_empty_and_a_runner_that_is_off(tmp_path):
    s = agent.load(tmp_path)
    svc = Svc(tmp_path, s)
    with pytest.raises(ValueError):
        chat.send(svc, "abc", "  ")
    s["agent"]["runner"] = "none"
    with pytest.raises(PermissionError):
        chat.send(svc, "abc", "sửa")
    assert not chat.running("abc")


def test_a_running_answer_left_by_a_stopped_server_is_failed(tmp_path):
    svc = Svc(tmp_path, agent.load(tmp_path))
    chat.save(svc._dir("x"), {"messages": [{"id": "a", "role": "agent", "status": "running", "text": ""}]})
    assert chat.view(svc, "x")["messages"][0]["status"] == "failed"
    assert json.loads((svc._dir("x") / "chat.json").read_text())["messages"][0]["status"] == "failed"


def test_earlier_open_notes_go_with_every_message(tmp_path):
    svc = Svc(tmp_path, agent.load(tmp_path))
    svc.mark_add("abc", [1209, 936, 1246, 978], "thiếu một tí")
    svc.mark_add("abc", [1, 1, 5, 5], "đã sửa")["done"] = True
    p = chat.build_prompt("abc", "xin chào", "split", [], "", svc.marks("abc", open_only=True))
    assert "1 earlier open note(s)" in p and "m0 [1209, 936, 1246, 978] 'thiếu một tí'" in p and "đã sửa" not in p
    assert "list of open problems" in p and "ask whether to fix them now" in p
    assert "earlier open note" not in chat.build_prompt("abc", "xin chào", "split", [], "", [])


def test_the_answer_says_whether_the_mockup_changed(tmp_path):
    # the stand-in edits labels.png when the prompt says "sửa", and only answers otherwise
    d = tmp_path / "t" / "abc"
    d.mkdir(parents=True)
    (d / "labels.png").write_bytes(b"x")
    fake = _exe(tmp_path / "claude", f'case "$*" in *sửa*) echo yy > "{d}/labels.png";; esac\n'
                'echo \'{"type":"result","result":"ok","is_error":false,"session_id":"S"}\'\n')
    s = agent.load(tmp_path)
    s["agent"]["command"] = str(fake)
    svc = Svc(tmp_path, s)
    chat.send(svc, "abc", "xin chào", "split")
    assert chat.view(svc, "abc")["messages"][-1]["changed"] is False  # chat.json / agent logs do not count
    chat.send(svc, "abc", "sửa nách", "split")
    assert chat.view(svc, "abc")["messages"][-1]["changed"] is True
