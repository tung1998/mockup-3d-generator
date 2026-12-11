"""A server started with a token turns away MCP calls without it: the agents it starts must send it."""
import json

from fullprint import agent

SETTINGS = {"agent": {"command": "claude", "mcp_url": "http://127.0.0.1:8090/mcp", "max_budget_usd": 0,
                      "timeout_s": 600}}


def _mcp(cmd):
    return json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"]["fullprint"]


def test_agents_send_the_server_token(monkeypatch, tmp_path):
    monkeypatch.setenv(agent.TOKEN_ENV, "s3cret")
    assert _mcp(agent.claude_cmd(SETTINGS, "hi", ""))["headers"] == {"Authorization": "Bearer s3cret"}
    cmd = agent.codex_cmd(SETTINGS, "", tmp_path / "out.txt")
    assert f'mcp_servers.fullprint.bearer_token_env_var="{agent.TOKEN_ENV}"' in cmd
    assert cmd[-1] == "-" and cmd[cmd.index("-o") + 1] == str(tmp_path / "out.txt")


def test_no_token_no_header(monkeypatch, tmp_path):
    monkeypatch.delenv(agent.TOKEN_ENV, raising=False)
    assert "headers" not in _mcp(agent.claude_cmd(SETTINGS, "hi", ""))
    assert not any("bearer_token_env_var" in c for c in agent.codex_cmd(SETTINGS, "", tmp_path / "o"))


def test_create_app_hands_its_token_to_agents(monkeypatch, tmp_path):
    from fullprint.server import create_app
    monkeypatch.delenv(agent.TOKEN_ENV, raising=False)
    create_app(tmp_path, [], "tok")
    import os
    assert os.environ[agent.TOKEN_ENV] == "tok"
