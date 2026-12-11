# AGENTS

Cài trên máy mới: `SETUP.md` (`scripts/setup.sh`). Đọc trước: `docs/ghi-chu-agent.md` (kiến thức, quyết định của người dùng, những hướng đã thử). Hướng dẫn chi tiết: `docs/README.md`.

- Package `fullprint` (Python 3.11+). Tests: `pytest -q` (opt-in diag: `AOP_GOLD_EVAL=1 pytest -q -s tests/test_zz_diag.py`).
- Server: `fullprint serve --port 8090 --root jobs/aop --read-root docs/samples`.
- 0đ by default; ask before any paid AI call (Codex is 0đ).
- Print templates live in `<root>/print-templates/<kind>/` (from PSDs via `fullprint print-template`); a mockup's
  template is fixed (its `printKind` or guessed); step 3's fit grid is `Layer.printGrid`
  (`GET|PUT /templates/{id}/print-grid/{piece}`).
- `fullprint/ai`, `fullprint/steps/{normalize,edges}.py`, `fullprint/vision.py` are copies from mockup-generate.
- Editing a mockup (chat in the app, or a fix the person asks): skill `.claude/skills/fullprint-edit` and its `rules.md` (the person's decisions, pitfalls).
- MCP tools (`.mcp.json` → http://127.0.0.1:8090/mcp, server must be running): aop_view / aop_issues / labels_* to inspect and fix pieces; template_* / mockup_render / print_files_render.
- Office process `fullprint-8090` runs the server with `--reload`: it reloads by itself when a merged diff changes
  `fullprint/`. Do not propose restart_process for code changes; only if its log shows it stuck or crashed.
