"""Who does what in a build (the setup page, `<root>/settings.json`), and the agent run.

Defaults (the person's choice, 2026-12-02): the image model is Codex (0đ) and only draws pictures - step 1's white
garment, step 2's panel map. Looking at the results, deciding to redo, fixing the panel map and fitting each piece's
grid is Claude Code's CLI (`claude -p`) following the project skills (.claude/skills/fullprint-mockup,
fullprint-grid-piece) with the fullprint MCP tools only: one run per step, one run per piece for step 3. The code
measures (fullprint/checks.py) and edits (grid ops) as tools; it decides nothing on its own (grid.auto_snap off)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent  # the project: claude runs here to find .claude/skills

DEFAULTS = {
    "image": {"provider": "codex",    # steps 1 and 2 draw with it
              "model": "",            # the API provider's image model (empty: its default; ai/models.py)
              "quality": ""},         # its quality level (empty: its default)
    "agent": {
        "runner": "claude-cli",       # claude-cli | codex-cli | none (the machine only: no look, no fix)
        "auth": "subscription",       # claude-cli: subscription (the Claude plan) | api_key (ANTHROPIC_API_KEY, per token)
        "command": "claude",
        "config_dir": "",             # CLAUDE_CONFIG_DIR for the runs (which sign-in); empty: ~/.claude
        "model": "",                  # steps 1, 2 (empty: the CLI's default)
        "piece_model": "sonnet",      # step 3, one run per piece
        "parallel": 2,                # pieces fitted at once
        "timeout_s": 900,             # per run
        "max_budget_usd": 0,          # > 0: --max-budget-usd per run (API-key sign-in only)
        "mcp_url": "http://127.0.0.1:8090/mcp",
    },
    "codex": {"command": "",          # the Codex CLI (images, and the agent when runner = codex-cli); empty: codex
              "home": "",             # CODEX_HOME (which sign-in); empty: ~/.codex
              "model": ""},           # its model for every call (empty: the plan's default)
    "grid": {"auto_snap": False,      # grid_auto's snap passes; off: the agent snaps where it sees fit
             "reference": True},      # step 3: the image model draws the numbered garment once, Claude reads it; on by
                                      # default since 2026-12-07 (off, every app run left the step out - the person:
                                      # "đều thiếu bước Ảnh lưới tham chiếu"; scores step=reference fails without it)
}

STEPS = ("white", "split", "grid")
RUNNERS = ("claude-cli", "codex-cli", "none")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif k in out:
            out[k] = v
    return out


def load(root: Path) -> dict:
    f = Path(root) / "settings.json"
    saved = json.loads(f.read_text()) if f.is_file() else {}
    return _merge(DEFAULTS, saved)


def save(root: Path, body: dict) -> dict:
    s = _merge(load(root), body or {})
    a = s["agent"]
    from fullprint.ai import PROVIDERS
    if s["image"]["provider"] not in PROVIDERS:
        raise ValueError(f"image.provider: {' | '.join(PROVIDERS)}")
    if a["runner"] not in RUNNERS:
        raise ValueError(f"agent.runner: {' | '.join(RUNNERS)}")
    if a["auth"] not in ("subscription", "api_key"):
        raise ValueError("agent.auth: subscription | api_key")
    from fullprint.ai.models import valid_model
    for k, v in [("image.model", s["image"]["model"]), ("codex.model", s["codex"]["model"]),
                 ("agent.model", a["model"]), ("agent.piece_model", a["piece_model"])]:
        if v and not valid_model(str(v)):
            raise ValueError(f"{k}: a model name")
    s["codex"] = {k: str(v or "").strip() for k, v in s["codex"].items()}
    a["parallel"] = max(1, min(6, int(a["parallel"])))
    a["timeout_s"] = max(60, min(7200, int(a["timeout_s"])))
    a["max_budget_usd"] = max(0.0, float(a["max_budget_usd"] or 0))
    s["grid"]["auto_snap"] = bool(s["grid"]["auto_snap"])
    s["grid"]["reference"] = bool(s["grid"]["reference"])
    (Path(root) / "settings.json").write_text(json.dumps(s, ensure_ascii=False, indent=2))
    return s


def claude_env(settings: dict) -> dict:
    """The runs' environment: the chosen sign-in (CLAUDE_CONFIG_DIR) and no API key, so a run counts against the
    Claude subscription, not per token - unless agent.auth is api_key (the key of the setup page / environment)."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    if settings["agent"].get("auth") == "api_key" and os.environ.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
    env.pop("CLAUDE_CONFIG_DIR", None)
    d = (settings["agent"].get("config_dir") or "").strip()
    if d:
        env["CLAUDE_CONFIG_DIR"] = str(Path(d).expanduser())
    return env


def config_dirs() -> list[str]:
    """Claude CLI sign-ins found on this machine: ~/.claude and any CLAUDE_CONFIG_DIR around (agent-office's)."""
    out = [str(Path("~/.claude").expanduser())]
    for d in [os.environ.get("CLAUDE_CONFIG_DIR", "")] + [str(x) for x in
                                                          Path("~/.agent-office/accounts").expanduser().glob("*")]:
        if d and d not in out and Path(d, ".claude.json").exists():
            out.append(d)
    return out


def claude_auth(settings: dict, path: str) -> dict:
    try:
        p = subprocess.run([path, "auth", "status"], capture_output=True, text=True, timeout=20,
                           env=claude_env(settings))
        d = json.loads(p.stdout)
        return {"logged_in": bool(d.get("loggedIn")), "method": d.get("authMethod"),
                "config": d.get("configDirectory"), "email": d.get("email")}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"logged_in": None}


def status(settings: dict) -> dict:
    """What is installed: the claude CLI (version, sign-in), the image providers that can run."""
    from fullprint.ai import available
    cmd = settings["agent"]["command"] or "claude"
    path = shutil.which(cmd)
    ver, auth = None, {"logged_in": None}
    if path:
        try:
            ver = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            ver = None
        auth = claude_auth(settings, path)
    from fullprint.connections import codex_status
    return {"claude": {"path": path, "version": ver, "auth": auth, "config_dirs": config_dirs()},
            "codex": codex_status(),
            "image_providers": available(),
            "skills": {n: (REPO / ".claude" / "skills" / n / "SKILL.md").is_file()
                       for n in ("fullprint-mockup", "fullprint-grid-piece", "fullprint-grid-reference")}}


# --- the run ------------------------------------------------------------------------------------------------------------
PROMPT_STEP = """Use the skill fullprint-mockup. Template id: {tid}. Do ONLY step {n} ({name}) - not the steps after it.
Image provider for the step's job: {provider} (do not use another one). Run it, check it, redo or fix it as the
skill says, then end with the step's short report: done / redone n times / what you fixed / what is left.
Anything you were missing (a tool, a check that is wrong, a harness step that undid your edit): agent_feedback."""
PROMPT_REF = """Use the skill fullprint-grid-reference. Template id: {tid}. Read the photo first (grid_reference_brief),
write the photo notes, then make the reference picture with grid_reference (provider {provider}) ONCE, check it and
list the labels not to trust as the skill says (never redraw: Codex only draws, Claude fixes). End with its short report."""
PROMPT_PIECE = """Use the skill fullprint-grid-piece. Template id: {tid}. Piece: {piece}. Only this piece. Do the seams,
then step 5 (the folds from the reference picture: grid_reference_view, read the labels, grid_labels) - skip it only
if grid_reference_view says there is no reference. F / B / L / R end with a decision: bent (grid_labels mode=bend) or
grid_reference_skip with the reason. A lattice no grid_edit op fixes, or a check that disagrees with what you see:
agent_feedback (kind grid / check, numbers). Before the report, always grid_check {piece} and print_review
piece={piece} (round 24 R ended "ok" from scores alone): a blue (squeezed) or magenta spot is a fault even when the
score passes. End with its short report line (say how many labels you used)."""


RULES = REPO / ".claude" / "skills" / "fullprint-edit" / "rules.md"


TOKEN_ENV = "MOCKGEN_AOP_TOKEN"  # the server's token (fullprint serve sets it): the agent's MCP calls carry it


def rules_text() -> str:
    """The person's decisions and the known pitfalls for editing a mockup: given to every run (the runs have only
    the MCP tools, they cannot open the file)."""
    return RULES.read_text() if RULES.is_file() else ""


def claude_cmd(settings: dict, prompt: str, model: str) -> list[str]:
    a = settings["agent"]
    server = {"type": "http", "url": a["mcp_url"]}
    if os.environ.get(TOKEN_ENV):  # a server started with a token turns away an agent that does not send it
        server["headers"] = {"Authorization": f"Bearer {os.environ[TOKEN_ENV]}"}
    mcp = json.dumps({"mcpServers": {"fullprint": server}})
    cmd = [shutil.which(a["command"]) or a["command"], "-p", prompt, "--output-format", "json",
           "--mcp-config", mcp, "--strict-mcp-config", "--allowedTools", "mcp__fullprint",
           "--permission-mode", "dontAsk"]
    if model:
        cmd += ["--model", model]
    rules = rules_text()
    if rules:
        cmd += ["--append-system-prompt", rules]
    if a["max_budget_usd"]:
        cmd += ["--max-budget-usd", str(a["max_budget_usd"])]
    return cmd


CODEX_PREFIX = """You work in this repo with the fullprint MCP tools (server "fullprint"). The skills named below are
files: read .claude/skills/<skill name>/SKILL.md (and any file it points to) first and follow it. Do the work only
through the fullprint tools; do not edit files or run the project's code.

"""


def codex_input(prompt: str) -> str:
    rules = rules_text()
    return CODEX_PREFIX + (f"{rules}\n\n" if rules else "") + prompt


def codex_cmd(settings: dict, model: str, out: Path) -> list[str]:
    """`codex exec` as the agent: the fullprint MCP server only (no user config), read-only sandbox (it reads the
    skill files), never asks; the prompt on stdin, its last message to `out`."""
    a = settings["agent"]
    cmd = [shutil.which(os.environ.get("CODEX_BIN", "codex")) or "codex", "exec", "--skip-git-repo-check",
           "--ephemeral", "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only", "--color", "never",
           "--json", "-C", str(REPO), "-c", f'mcp_servers.fullprint.url="{a["mcp_url"]}"',
           "-c", f'mcp_servers.fullprint.tool_timeout_sec={a["timeout_s"]}', "-c", 'approval_policy="never"',
           "-o", str(out)]
    if os.environ.get(TOKEN_ENV):
        cmd[-2:-2] = ["-c", f'mcp_servers.fullprint.bearer_token_env_var="{TOKEN_ENV}"']
    if model:
        cmd += ["-m", model]
    return cmd + ["-"]


def run_codex(settings: dict, prompt: str, log: Path) -> dict:
    """One `codex exec` run (the ChatGPT plan, 0đ); its events and last message kept in `log`."""
    t0 = time.time()
    out = log.with_suffix(".last.txt")
    model = settings["codex"].get("model") or ""
    try:
        p = subprocess.run(codex_cmd(settings, model, out), input=codex_input(prompt), cwd=REPO,
                           capture_output=True, text=True, timeout=settings["agent"]["timeout_s"])
        stdout, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        stdout, err, code = exc.stdout or "", f"timeout after {settings['agent']['timeout_s']} s", -1
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace")
    log.write_text(json.dumps({"runner": "codex-cli", "prompt": prompt, "model": model, "code": code,
                               "stdout": stdout[-20000:], "stderr": err[-4000:]}, ensure_ascii=False, indent=1))
    report = out.read_text() if out.is_file() else ""
    turns = sum('"turn.completed"' in line for line in stdout.splitlines())
    if not report:
        from fullprint.ai.codex import _failure
        report = _failure(stdout, err)
    return {"ok": code == 0 and out.is_file(), "report": report[-3000:], "cost_usd": 0.0, "turns": turns or None,
            "s": round(time.time() - t0, 1)}


def run_agent(settings: dict, prompt: str, model: str, log: Path) -> dict:
    """One run by the chosen runner (claude-cli: `model`; codex-cli: codex.model)."""
    if settings["agent"]["runner"] == "codex-cli":
        return run_codex(settings, prompt, log)
    return run_claude(settings, prompt, model, log)


def runner_ready(settings: dict) -> str | None:
    """Why the chosen runner cannot run on this server, None when it can."""
    r = settings["agent"]["runner"]
    if r == "none":
        return "the agent is off on the setup page (agent.runner = none)"
    st = status(settings)
    if r == "codex-cli":
        if not st["codex"]["path"]:
            return "the codex CLI is not installed on this server"
        return None if st["codex"]["logged_in"] else "the codex CLI is not signed in (codex login)"
    if not st["claude"]["path"]:
        return f"the claude CLI ({settings['agent']['command']}) is not installed on this server"
    if settings["agent"].get("auth") == "api_key" and not os.environ.get("ANTHROPIC_API_KEY"):
        return "agent.auth = api_key but no Anthropic API key is set (setup page)"
    return None


def run_claude(settings: dict, prompt: str, model: str, log: Path) -> dict:
    """One `claude -p` run in the project (its skills); its JSON answer kept in `log`."""
    t0 = time.time()
    try:
        p = subprocess.run(claude_cmd(settings, prompt, model), cwd=REPO, capture_output=True, text=True,
                           timeout=settings["agent"]["timeout_s"], env=claude_env(settings))
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        out, err, code = exc.stdout or "", f"timeout after {settings['agent']['timeout_s']} s", -1
    log.write_text(json.dumps({"prompt": prompt, "model": model, "code": code, "stdout": out, "stderr": err[-4000:]},
                              ensure_ascii=False, indent=1))
    try:
        data = json.loads(out) if out else {}
    except ValueError:
        data = {"result": out[-2000:]}
    ok = code == 0 and not data.get("is_error")
    return {"ok": ok, **({"error_type": data["api_error"]} if not ok and data.get("api_error") else {}),
            "report": str(data.get("result") or err or "")[-3000:], "cost_usd": data.get("total_cost_usd"),
            "turns": data.get("num_turns"), "s": round(time.time() - t0, 1)}


class AgentRun:
    """The build of one template by the agent: steps in order, step 3 one run per piece (a few at once). Its state
    is `agent.json` in the template's folder (the app polls it), each run's output under agent/<run id>/."""

    def __init__(self, svc, template_id: str, settings: dict, steps=STEPS, pieces=None):
        self.svc, self.tid, self.s = svc, template_id, settings
        self.steps = [x for x in STEPS if x in (steps or STEPS)]
        self.pieces = pieces
        self.dir = svc._dir(template_id)

    def _save(self, state):
        (self.dir / "agent.json").write_text(json.dumps(state, ensure_ascii=False))

    def __call__(self, job_id: str) -> dict:
        logs = self.dir / "agent" / job_id
        logs.mkdir(parents=True, exist_ok=True)
        state = {"status": "running", "passed": False, "job": job_id, "started": time.time(), "steps": []}
        self._save(state)
        try:
            for name in self.steps:
                item = {"step": name, "status": "running", "started": time.time()}
                state["steps"].append(item)
                self._save(state)
                if name in ("white", "split"):
                    prompt = PROMPT_STEP.format(tid=self.tid, n=STEPS.index(name) + 1, name=name,
                                                provider=self.s["image"]["provider"])
                    r = run_agent(self.s, prompt, self.s["agent"]["model"], logs / f"{name}.json")
                    item.update(r)
                    item["status"] = "done" if r["ok"] else "failed"
                    self._save(state)
                    if not r["ok"]:
                        item.update(passed=False, finished=time.time())
                        if r.get("error_type"):
                            state["error_type"] = r["error_type"]
                        raise RuntimeError(f"step {name}: {r['report'][:300]}")
                else:
                    item["pieces"] = {}
                    pieces = self.pieces or self._pieces()
                    self._reference(item, state, pieces)
                    # A missing reference can be worked around, an exhausted runner cannot. Do not launch every
                    # piece against the same plan limit (round 19: seven more calls, all failed without tools).
                    if item.get("runner_error") == "usage_limit_reached":
                        item.update(status="failed", scores=self._scores(("reference", "fit")), finished=time.time())
                        raise RuntimeError(f"usage_limit_reached: {item.get('reference_report', '')[:300]}")

                    def one(p):
                        item["pieces"][p] = {"status": "running"}
                        self._save(state)
                        r = run_agent(self.s, PROMPT_PIECE.format(tid=self.tid, piece=p),
                                       self.s["agent"]["piece_model"], logs / f"grid-{p}.json")
                        item["pieces"][p] = {**r, "status": "done" if r["ok"] else "failed"}
                        self._save(state)
                        return r
                    with ThreadPoolExecutor(max_workers=self.s["agent"]["parallel"]) as pool:
                        results = list(pool.map(one, pieces))
                    item["status"] = "done" if all(r["ok"] for r in results) else "failed"
                item["scores"] = self._scores(("white",) if name == "white" else ("split",) if name == "split"
                                              else ("reference", "fit"))
                if name == "grid":  # a run that ended is not a piece that passes (round 20: R "ok", fit not ok)
                    failing = (item["scores"].get("fit") or {}).get("failing") or {}
                    for p, r in item["pieces"].items():
                        r["passed"] = bool(r.get("ok")) and p not in failing
                item["finished"] = time.time()
                if name in ("white", "split"):
                    verdict = item["scores"][name]
                    item["passed"] = verdict["ok"]
                    if not item["passed"]:
                        item["status"] = "failed"
                        self._save(state)
                        raise RuntimeError(f"step {name}: score not passed: {verdict}")
                self._save(state)
            state["status"] = "done" if all(i["status"] == "done" for i in state["steps"]) else "failed"
            # a run that ended is not a template that passes: the step scores say whether it does (round 14: every
            # run "done", F fit 0)
            state["passed"] = all(s.get("ok") for i in state["steps"] for s in (i.get("scores") or {}).values())
        except Exception as exc:  # noqa: BLE001 - the state reports it
            state.update(status="failed", error=str(exc)[:400])
            raise
        finally:
            state["finished"] = time.time()
            self._save(state)
        return state

    def _scores(self, steps) -> dict:
        """The steps' scores after the agent's run: {step: {score, ok, failing pieces}} (an error: not ok)."""
        out = {}
        for st in steps:
            try:
                s = self.svc.step_score(self.tid, st)
                bad = {k: v.get("score") for k, v in (s.get("pieces") or {}).items()
                       if isinstance(v, dict) and v.get("ok") is False}
                out[st] = {"score": s.get("score"), "ok": bool(s.get("ok")), **({"failing": bad} if bad else {})}
            except Exception as exc:  # noqa: BLE001 - reported, the run still ends
                out[st] = {"score": None, "ok": False, "error": str(exc)[:200]}
        return out

    def _reference(self, item: dict, state: dict, pieces=()) -> None:
        """Step 3's reference picture, once per template, before the pieces: a Claude run reads the photo, writes the
        prompt's photo notes and has the image model draw (skill fullprint-grid-reference); each piece's run reads
        the picture. No picture (no white photo, the run failed): the pieces are fitted without it."""
        from fullprint.gridref import REF_FILE
        if (self.dir / REF_FILE).is_file() or not self.s["grid"].get("reference", True):
            return
        if pieces and not set(pieces) & {"F", "B", "L", "R"}:
            item["reference"] = "skipped: no body / sleeve piece (a cap)"  # the numbered-garment picture is a shirt's
            return
        item["reference"] = "running"
        self._save(state)
        try:  # step A (read the photo, write the notes) and B (draw once, check) by Claude, the drawing by Codex
            r = run_agent(self.s, PROMPT_REF.format(tid=self.tid, provider=self.s["image"]["provider"]),
                           self.s["agent"]["model"], self.dir / "agent" / state["job"] / "reference.json")
            item["reference"] = "done" if r["ok"] and (self.dir / REF_FILE).is_file() else \
                f"failed: {r['report'][:160]}"
            item["reference_report"] = r["report"][-1500:]
            if not r["ok"] and r.get("error_type"):
                item["runner_error"] = r["error_type"]
        except Exception as exc:  # noqa: BLE001 - the pieces go on without it
            item["reference"] = f"failed: {exc}"[:200]
        self._save(state)

    def _pieces(self) -> list[str]:
        t, _ = self.svc._load(self.tid)
        return [layer.piece for layer in t.layers if layer.printable and layer.mesh is not None]
