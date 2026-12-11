# mockup-generate-fullprint

Tool tạo mockup in toàn thân (all-over-print, áo cắt may): từ một ảnh áo → tách mảnh → ghép template in → design → mockup + file in. 0đ (chỉ Codex khi AI dựng tự động).

Tách ra từ `mockup-generate` (trước đây là `mockgen/aop`). Package: `fullprint`.

## Cài trên máy mới

Cho AI cài: bảo nó đọc **[SETUP.md](SETUP.md)** và làm theo (có lệnh kiểm tra từng bước).

```bash
git clone git@ssh.bitbucket.org:senprints/mockup-ai-generator-3d.git && cd mockup-ai-generator-3d
scripts/setup.sh          # uv + .venv + dữ liệu khởi tạo (seed/aop: template in, quy tắc prompt) + pytest
.venv/bin/fullprint serve --port 8090 --root jobs/aop --read-root docs/samples --reload
```

Mở **http://127.0.0.1:8090/app#/setup** (nút ⚙ Cài đặt) và chọn:

1. **Tạo ảnh bằng gì?** Chọn một cách, điền đúng ô hiện ra rồi bấm "Kiểm tra" (không tốn tiền):

   | Cách | Cần gì | Chi phí |
   |---|---|---|
   | Codex CLI (mặc định) | `npm i -g @openai/codex` rồi `codex login` (gói ChatGPT) | 0đ |
   | OpenAI API | API key (platform.openai.com) | trả phí |
   | Google Gemini API | API key (aistudio.google.com) | trả phí, có hạn mức thử |
   | OpenRouter | API key (openrouter.ai), một key nhiều model | trả phí |
   | fal.ai | API key (fal.ai) | trả phí |
   | Azure OpenAI | Endpoint + key; ô Model = tên deployment | trả phí |
   | Máy chủ tương thích OpenAI | Địa chỉ `.../v1` (LiteLLM, LocalAI...), key tuỳ chọn | tuỳ máy chủ |

2. **Agent xem và sửa**: Claude Code CLI (`npm i -g @anthropic-ai/claude-code`, chạy `claude` một lần để đăng
   nhập), Codex CLI, hoặc Tắt.
3. Bấm **Lưu cài đặt**. Các tuỳ chọn khác nằm trong "Nâng cao", không cần đụng tới.

Key lưu ở `jobs/aop/secrets.json` (quyền 600), không gửi lại trình duyệt. Biến môi trường cũng được:
`OPENAI_API_KEY`, `GEMINI_API_KEY`, `FAL_KEY`, `OPENROUTER_API_KEY`, `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_API_KEY`,
`OPENAI_COMPAT_BASE_URL` (+ `OPENAI_COMPAT_API_KEY`), `ANTHROPIC_API_KEY`.

Template in (`jobs/aop/print-templates/`) có sẵn từ `seed/aop`; nhập lại từ PSD: `.venv/bin/fullprint print-template <file.psd> --root jobs/aop`.

## Chạy

```bash
.venv/bin/fullprint serve --port 8090 --root jobs/aop --read-root docs/samples
#   app:    http://127.0.0.1:8090/app   (1. chuẩn hoá · 2. tách mảnh · 3. ghép template · 4. thiết kế)
#   editor: http://127.0.0.1:8090/editor?t=<id>     MCP: http://127.0.0.1:8090/mcp
.venv/bin/pytest -q
```

## Cấu trúc

- `fullprint/` — template, tách mảnh (`auto.py`, `layers.py`), lưới + ARAP (`geometry.py`), render, template in PSD
  (`psd.py`, `printfile.py`), REST (`api.py`), MCP (`mcp_tools.py`), web (`static/`).
- `fullprint/ai/` — client Codex / Gemini / OpenAI / fal (chép từ `mockgen.ai`).
- `fullprint/steps/normalize.py`, `edges.py`, `fullprint/vision.py` — chép từ mockgen (chuẩn hoá ảnh, đo mép, SAM/depth).
- `scripts/aop_*.py` — vòng đo / thử nghiệm; `docs/` — hướng dẫn chi tiết (`docs/README.md`), mẫu.

Dữ liệu (`jobs/`) không nằm trong git. Biến môi trường giữ như cũ: `MOCKGEN_AOP_DIR`, `MOCKGEN_AOP_TOKEN`.
