# AGENTS

- Package `fullprint` (Python 3.11+). Tests: `pytest -q` (opt-in diag: `AOP_GOLD_EVAL=1 pytest -q -s tests/test_zz_diag.py`).
- Server: `fullprint serve --port 8090 --root jobs/aop --read-root docs/samples`.
- 0đ by default; ask before any paid AI call (Codex is 0đ).
- Print templates live in `<root>/print-templates/<kind>/` (from PSDs via `fullprint print-template`); a mockup's
  template is fixed (its `printKind` or guessed); step 3's fit grid is `Layer.printGrid`
  (`GET|PUT /templates/{id}/print-grid/{piece}`).
- `fullprint/ai`, `fullprint/steps/{normalize,edges}.py`, `fullprint/vision.py` are copies from mockup-generate.
