"""The setup page's settings and the agent run (fullprint/agent.py) with a stand-in for the claude CLI: no AI."""
import json
import os
import stat

import pytest

from fastapi.testclient import TestClient

from fullprint import agent
from fullprint.server import create_app


def test_settings_default_to_codex_and_claude_and_validate(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8090") as c:
        s = c.get("/settings").json()
        assert s["image"]["provider"] == "codex" and s["agent"]["runner"] == "claude-cli"
        assert s["agent"]["piece_model"] == "sonnet" and s["grid"]["auto_snap"] is False
        assert c.put("/settings", json={"agent": {"parallel": 99}}).json()["agent"]["parallel"] == 6
        assert c.put("/settings", json={"image": {"provider": "nope"}}).status_code == 422
        assert c.get("/settings").json()["agent"]["parallel"] == 6  # kept
        st = c.get("/settings/status").json()
        assert "codex" in st["image_providers"] and set(st["skills"]) == {"fullprint-mockup", "fullprint-grid-piece", "fullprint-grid-reference"}


def test_claude_command_only_gets_the_fullprint_tools():
    s = agent.load("/nonexistent")
    cmd = agent.claude_cmd(s, "hi", "sonnet")
    assert cmd[1:3] == ["-p", "hi"] and "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--allowedTools") + 1] == "mcp__fullprint"
    assert json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"]["fullprint"]["url"].endswith("/mcp")
    assert cmd[cmd.index("--model") + 1] == "sonnet" and "--max-budget-usd" not in cmd


def test_agent_run_one_claude_per_step_and_per_piece(tmp_path):
    fake = tmp_path / "claude"
    fake.write_text('#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
                    'echo "$@" >> "$(dirname "$0")/calls.txt"\n'
                    'echo \'{"result": "ok report", "is_error": false, "num_turns": 3, "total_cost_usd": 0}\'\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    class Svc:
        def _dir(self, tid):
            d = tmp_path / "t" / tid
            d.mkdir(parents=True, exist_ok=True)
            return d

    s = agent.load(tmp_path)
    s["agent"]["command"] = str(fake)
    run = agent.AgentRun(Svc(), "abc", s, ["white", "grid"], pieces=["F", "collar"])
    state = run("job1")
    assert state["status"] == "done" and [x["step"] for x in state["steps"]] == ["white", "grid"]
    assert set(state["steps"][1]["pieces"]) == {"F", "collar"}
    calls = (tmp_path / "calls.txt").read_text()
    assert calls.count("--strict-mcp-config") == 3 and "Do ONLY step 1 (white)" in calls and "Piece: collar" in calls
    assert (tmp_path / "t" / "abc" / "agent" / "job1" / "grid-F.json").is_file()
    assert json.loads((tmp_path / "t" / "abc" / "agent.json").read_text())["status"] == "done"
    os.remove(tmp_path / "calls.txt")


@pytest.fixture
def keep_env():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_api_keys_saved_applied_never_sent_back(tmp_path, keep_env):
    from fullprint import connections
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8090") as c:
        r = c.put("/settings", json={"secrets": {"gemini": "gm-secret-12345678"}, "codex": {"model": "gpt-5-codex"}})
        assert r.status_code == 200 and "gm-secret" not in r.text
        assert os.environ["GEMINI_API_KEY"] == "gm-secret-12345678" and os.environ["CODEX_MODEL"] == "gpt-5-codex"
        st = c.get("/settings/status")
        assert "gm-secret" not in st.text and st.json()["keys"]["gemini"] == {"set": True, "source": "page", "hint": "…5678"}
        assert st.json()["image_providers"]["gemini"] is True and "codex" in st.json()
        assert (tmp_path / "secrets.json").stat().st_mode & 0o077 == 0
        assert c.put("/settings", json={"secrets": {"nope": "x"}}).status_code == 422
        c.put("/settings", json={"secrets": {"gemini": ""}})
        assert os.environ.get("GEMINI_API_KEY") == connections._ENV0["GEMINI_API_KEY"]
        assert c.post("/settings/test/nope").status_code == 422


def test_claude_api_key_only_when_chosen(keep_env):
    os.environ["ANTHROPIC_API_KEY"] = "sk-ant-x"
    s = agent.load("/nonexistent")
    assert "ANTHROPIC_API_KEY" not in agent.claude_env(s)
    s["agent"]["auth"] = "api_key"
    assert agent.claude_env(s)["ANTHROPIC_API_KEY"] == "sk-ant-x"


def test_agent_run_with_codex_cli(tmp_path, keep_env):
    fake = tmp_path / "codex"
    # the stand-in writes its last message to the file after -o and keeps its arguments and stdin
    fake.write_text('#!/bin/sh\nd="$(dirname "$0")"\necho "$@" >> "$d/calls.txt"\ncat >> "$d/stdin.txt"\n'
                    'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then echo "codex report" > "$2"; fi; shift; done\n'
                    'echo \'{"type":"turn.completed","usage":{}}\'\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    os.environ["CODEX_BIN"] = str(fake)

    class Svc:
        def _dir(self, tid):
            d = tmp_path / "t" / tid
            d.mkdir(parents=True, exist_ok=True)
            return d

    s = agent.load(tmp_path)
    s["agent"]["runner"] = "codex-cli"
    state = agent.AgentRun(Svc(), "abc", s, ["split"])("job1")
    assert state["status"] == "done" and state["steps"][0]["report"].strip() == "codex report"
    calls = (tmp_path / "calls.txt").read_text()
    assert 'mcp_servers.fullprint.url="http://127.0.0.1:8090/mcp"' in calls and "--sandbox read-only" in calls
    stdin = (tmp_path / "stdin.txt").read_text()
    assert ".claude/skills/<skill name>/SKILL.md" in stdin and "Do ONLY step 2 (split)" in stdin
    assert agent.save(tmp_path, {"agent": {"runner": "codex-cli"}})["agent"]["runner"] == "codex-cli"
