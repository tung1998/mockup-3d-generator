"""The setup page's settings and the agent run (fullprint/agent.py) with a stand-in for the claude CLI: no AI."""
import json
import os
import stat
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

from fullprint import agent
from fullprint.server import create_app


def test_claude_preserves_usage_limit_error(tmp_path, monkeypatch):
    data = {"is_error": True, "api_error": "usage_limit_reached",
            "api_error_status": 429, "result": "You've hit your 5-hour limit"}
    monkeypatch.setattr(agent.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout=json.dumps(data), stderr="", returncode=1))
    result = agent.run_claude(agent.load(tmp_path), "reference", "", tmp_path / "run.json")
    assert not result["ok"]
    assert result["error_type"] == "usage_limit_reached"


@pytest.mark.parametrize("step", ["white", "split"])
def test_step_runner_limit_records_finished_and_top_level_error(tmp_path, monkeypatch, step):
    calls = []

    def run(*args):
        calls.append(args[1])
        return {"ok": False, "error_type": "usage_limit_reached", "report": "plan limit", "s": 2.1}

    class Svc:
        def _dir(self, tid):
            return tmp_path

    monkeypatch.setattr(agent, "run_agent", run)
    with pytest.raises(RuntimeError, match="plan limit"):
        agent.AgentRun(Svc(), "abc", agent.load(tmp_path), [step, "grid"], pieces=["F"])("job")
    state = json.loads((tmp_path / "agent.json").read_text())
    assert len(calls) == 1
    assert state["error_type"] == "usage_limit_reached"
    assert state["status"] == "failed" and state["passed"] is False
    item = state["steps"][0]
    assert item["status"] == "failed" and item["passed"] is False
    assert item["started"] <= item["finished"] <= state["finished"]
    assert "scores" not in item  # no completed step: do not invent garment scores


def test_reference_usage_limit_stops_before_piece_runs(tmp_path, monkeypatch):
    calls = []

    def run(*args):
        calls.append(args[1])
        return {"ok": False, "error_type": "usage_limit_reached", "report": "plan limit"}

    class Svc:
        def _dir(self, tid):
            return tmp_path

        def step_score(self, tid, step):
            return {"score": 20 if step == "reference" else 26, "ok": False}

    monkeypatch.setattr(agent, "run_agent", run)
    with pytest.raises(RuntimeError, match="usage_limit_reached"):
        agent.AgentRun(Svc(), "abc", agent.load(tmp_path), ["grid"], pieces=["F", "L"])("job")
    state = json.loads((tmp_path / "agent.json").read_text())
    assert len(calls) == 1  # reference only; no calls to an exhausted runner for the pieces
    assert state["status"] == "failed" and state["passed"] is False
    grid = state["steps"][0]
    assert grid["status"] == "failed" and grid["pieces"] == {}
    assert grid["scores"]["fit"]["score"] == 26 and "finished" in grid


@pytest.mark.parametrize("step,score", [
    ("white", {"score": 60, "ok": False}),
    ("split", {"score": 95, "ok": False, "pieces": {"L": {"score": 87, "ok": False}}}),
    ("split", {"score": 94, "ok": False}),
    ("split", None),
])
def test_failed_step_score_stops_before_next_agent(tmp_path, monkeypatch, step, score):
    calls = []

    def run(*args):
        calls.append(args[1])
        return {"ok": True, "report": "runner finished, garment still fails"}

    class Svc:
        def _dir(self, tid):
            return tmp_path

        def step_score(self, tid, name):
            if name == step:
                if score is None:
                    raise RuntimeError("cannot score")
                return score
            return {"score": 100, "ok": True}

    monkeypatch.setattr(agent, "run_agent", run)
    with pytest.raises(RuntimeError, match=f"step {step}.*not passed"):
        agent.AgentRun(Svc(), "abc", agent.load(tmp_path), [step, "grid"], pieces=["F"])("job")
    state = json.loads((tmp_path / "agent.json").read_text())
    assert len(calls) == 1
    assert state["status"] == "failed" and not state["passed"]
    item = state["steps"][0]
    assert item["ok"] and item["status"] == "failed" and item["passed"] is False
    assert item["scores"][step]["ok"] is False and item["finished"] >= item["started"]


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


def test_piece_run_that_ends_is_not_a_piece_that_passes(tmp_path, monkeypatch):
    # round 20: the R run ended fine (ok) while its fit was not ok (47 flip px); the state said nothing per piece
    monkeypatch.setattr(agent, "run_agent", lambda *a: {"ok": True, "report": "done"})

    class Svc:
        def _dir(self, tid):
            return tmp_path

        def step_score(self, tid, step):
            if step == "fit":
                return {"score": 91, "ok": False, "pieces": {"B": {"score": 100, "ok": True},
                                                            "R": {"score": 91, "ok": False}}}
            return {"score": 100, "ok": True}

    (tmp_path / "grid_ref.png").write_bytes(b"x")  # a reference already made: no reference run
    st = agent.AgentRun(Svc(), "abc", agent.load(tmp_path), ["grid"], pieces=["B", "R"])("job")
    pieces = st["steps"][0]["pieces"]
    assert pieces["B"]["passed"] and not pieces["R"]["passed"] and not st["passed"]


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

        def step_score(self, tid, step):
            return {"score": 100, "ok": True}

    s = agent.load(tmp_path)
    s["agent"]["command"] = str(fake)
    run = agent.AgentRun(Svc(), "abc", s, ["white", "grid"], pieces=["F", "collar"])
    state = run("job1")
    assert state["status"] == "done" and [x["step"] for x in state["steps"]] == ["white", "grid"]
    assert set(state["steps"][1]["pieces"]) == {"F", "collar"}
    calls = (tmp_path / "calls.txt").read_text()
    # white, the reference picture (on by default: the person, "đều thiếu bước Ảnh lưới tham chiếu"), F, collar
    assert calls.count("--strict-mcp-config") == 4 and "Do ONLY step 1 (white)" in calls and "Piece: collar" in calls
    assert "fullprint-grid-reference" in calls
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

        def step_score(self, tid, step):
            return {"score": 100, "ok": True}

    s = agent.load(tmp_path)
    s["agent"]["runner"] = "codex-cli"
    state = agent.AgentRun(Svc(), "abc", s, ["split"])("job1")
    assert state["status"] == "done" and state["steps"][0]["report"].strip() == "codex report"
    calls = (tmp_path / "calls.txt").read_text()
    assert 'mcp_servers.fullprint.url="http://127.0.0.1:8090/mcp"' in calls and "--sandbox read-only" in calls
    stdin = (tmp_path / "stdin.txt").read_text()
    assert ".claude/skills/<skill name>/SKILL.md" in stdin and "Do ONLY step 2 (split)" in stdin
    assert agent.save(tmp_path, {"agent": {"runner": "codex-cli"}})["agent"]["runner"] == "codex-cli"


def test_a_run_the_restart_cut_is_not_running_for_ever(tmp_path):
    """agent.json left "running" by a server restart blocked every new run (gen0043, 2026-12-10)."""
    import json
    from fullprint.service import Service
    svc = Service(tmp_path)
    d = tmp_path / "templates" / "abc123def456"
    d.mkdir(parents=True)
    (d / "template.json").write_text(json.dumps({"id": "abc123def456", "image": "image.png", "layers": []}))
    (d / "agent.json").write_text(json.dumps({"status": "running", "job": "gone", "steps": []}))
    st = svc.agent_state("abc123def456")
    assert st["status"] == "failed" and "restarted" in st["error"]
