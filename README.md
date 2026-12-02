# mockup-generate-fullprint

Tool tạo mockup in toàn thân (all-over-print, áo cắt may): từ một ảnh áo → tách mảnh → ghép template in → design → mockup + file in. 0đ (chỉ Codex khi AI dựng tự động).

Tách ra từ `mockup-generate` (trước đây là `mockgen/aop`). Package: `fullprint`.

## Chạy

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/fullprint serve --port 8090 --root jobs/aop --read-root docs/samples
#   app:    http://127.0.0.1:8090/app   (1. chuẩn hoá · 2. tách mảnh · 3. ghép template · 4. thiết kế)
#   editor: http://127.0.0.1:8090/editor?t=<id>     MCP: http://127.0.0.1:8090/mcp
.venv/bin/fullprint print-template AOP-sweat-template.psd --root jobs/aop   # nhập template in từ PSD
.venv/bin/pytest -q
```

## Cấu trúc

- `fullprint/` — template, tách mảnh (`auto.py`, `layers.py`), lưới + ARAP (`geometry.py`), render, template in PSD
  (`psd.py`, `printfile.py`), REST (`api.py`), MCP (`mcp_tools.py`), web (`static/`).
- `fullprint/ai/` — client Codex / Gemini / OpenAI / fal (chép từ `mockgen.ai`).
- `fullprint/steps/normalize.py`, `edges.py`, `fullprint/vision.py` — chép từ mockgen (chuẩn hoá ảnh, đo mép, SAM/depth).
- `scripts/aop_*.py` — vòng đo / thử nghiệm; `docs/` — hướng dẫn chi tiết (`docs/README.md`), mẫu.

Dữ liệu (`jobs/`) không nằm trong git. Biến môi trường giữ như cũ: `MOCKGEN_AOP_DIR`, `MOCKGEN_AOP_TOKEN`.
