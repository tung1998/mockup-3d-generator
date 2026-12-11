# SETUP: cài fullprint trên máy mới (cho AI làm theo)

Tài liệu này viết để một agent AI (Claude Code, Codex…) đọc sau khi clone và tự cài từ đầu đến khi chạy được.
Làm lần lượt từng bước, bước nào cũng có lệnh kiểm tra; bước nào trượt thì dừng lại sửa, đừng đi tiếp.

## 0. Cần có trên máy

| Thứ | Để làm gì | Bắt buộc |
|---|---|---|
| git, bash, curl | clone, chạy script | có |
| `uv` (tự tải Python 3.11) | môi trường Python | có (script tự cài) |
| Codex CLI: `npm i -g @openai/codex`, rồi `codex login` (gói ChatGPT) | vẽ ảnh bước 1, 2, ảnh lưới tham chiếu, đường chỉ (0đ) | có, nếu không dùng nhà API trả phí |
| Claude Code CLI: `npm i -g @anthropic-ai/claude-code`, chạy `claude` một lần để đăng nhập | agent xem và sửa từng bước (skill trong `.claude/skills/`) | nên có |
| Node.js ≥ 18 | để cài hai CLI trên | khi cài CLI |

Đăng nhập Codex / Claude cần người dùng thao tác (trình duyệt): agent chỉ nhắc, không tự làm thay, không hỏi mật khẩu.
Không gọi AI trả phí khi chưa hỏi người dùng (Codex là 0đ).

## 1. Clone

```bash
git clone git@ssh.bitbucket.org:senprints/mockup-ai-generator-3d.git
cd mockup-ai-generator-3d
```

## 2. Cài (một lệnh)

```bash
scripts/setup.sh          # thêm --no-test để bỏ pytest (~7 phút)
```

Script làm:
1. Cài `uv` nếu thiếu, tạo `.venv` (Python 3.11), `uv pip install -e '.[dev]'`.
2. Tạo thư mục dữ liệu `jobs/aop` (hoặc `$MOCKGEN_AOP_DIR`) và chép **dữ liệu khởi tạo** từ `seed/aop/` vào, không
   ghi đè file đã có:
   - `print-templates/<tee|sweat|hoodie|cap>/`: template in (cấu trúc mảnh, đường may, lưới đánh số). Bản gốc là PSD
     350–450 MB mỗi cái, không nằm trong git; đây là bản đã tách sẵn.
   - `prompt_rules.json`: các quy tắc prompt đã học qua nhiều vòng (trang `#/rules`).
   - `gridref_lessons.json`: bài học cũ của ảnh lưới tham chiếu (tự nhập vào `prompt_rules.json` lần đầu).
3. `pytest -q -x`, rồi báo `codex` / `claude` có trên PATH chưa.

Kiểm tra: dòng cuối của pytest là `N passed, M skipped`, không có `failed`. Các test cần dữ liệu riêng của máy gốc
(mẫu `gen00..`, gold) tự `skip`, đó là bình thường.

## 3. Chạy server

```bash
.venv/bin/fullprint serve --port 8090 --root jobs/aop --read-root docs/samples --reload
```

- App: http://127.0.0.1:8090/app (1 chuẩn hoá · 2 tách mảnh · 3 ghép template · 4 thiết kế)
- MCP: http://127.0.0.1:8090/mcp (`.mcp.json` trong repo đã trỏ tới đây: Claude Code mở trong repo sẽ thấy tool `fullprint`)
- `--reload`: sửa code trong `fullprint/` là server tự nạp lại.

Kiểm tra (server phải đang chạy):

```bash
curl -s http://127.0.0.1:8090/print-templates | head -c 300   # có tee, sweat, hoodie, cap
curl -s http://127.0.0.1:8090/settings | head -c 300
curl -s -X POST http://127.0.0.1:8090/settings/test/codex     # Codex sẵn sàng? (không tốn tiền)
curl -s -X POST http://127.0.0.1:8090/settings/test/claude    # Claude CLI sẵn sàng?
```

## 4. Cài đặt trong app

Mở http://127.0.0.1:8090/app#/setup (nút ⚙), hoặc `PUT /settings`:

1. **Tạo ảnh**: mặc định Codex CLI (0đ). Nhà API (OpenAI, Gemini, OpenRouter, fal, Azure, máy chủ tương thích OpenAI)
   là trả phí: chỉ chọn khi người dùng đồng ý. Key lưu ở `jobs/aop/secrets.json` (quyền 600), hoặc biến môi trường
   (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `FAL_KEY`, `OPENROUTER_API_KEY`, …).
   fal.ai: key ở https://fal.ai/dashboard/keys (dạng `id:secret`), nút Kiểm tra gọi danh sách model của fal để thử
   key (không tốn tiền). Model mặc định `fal-ai/nano-banana-pro/edit`; ảnh lưới tham chiếu (bước 3) gửi 2 ảnh nên
   cần Nano Banana hoặc Seedream, Flux Kontext chỉ nhận 1 ảnh. Mọi bước vẽ (ảnh trắng, tô mảnh, đường chỉ, ảnh lưới
   tham chiếu) đều dùng nhà ảnh đã chọn ở đây, tính tiền theo ảnh.
2. **Agent**: Claude Code CLI (mặc định, đăng nhập gói Claude), Codex CLI, hoặc Tắt. Ô "thư mục cấu hình"
   (`agent.config_dir` = `CLAUDE_CONFIG_DIR`) để trống là dùng `~/.claude`; đừng chép đường dẫn từ máy khác.
3. Bấm **Kiểm tra** từng mục, rồi **Lưu cài đặt**.

## 5. Thử một mẫu từ đầu

1. Trên app: tải lên một ảnh áo (áo thun / nỉ / hoodie, hoặc mũ lưỡi trai), chạy bước 1 → 4.
   Hoặc cho agent làm cả quy trình: `POST /templates/{id}/agent`.
2. Agent làm tay qua MCP thì đọc skill trước: `.claude/skills/fullprint-mockup/SKILL.md` (điều phối 3 bước),
   `fullprint-grid-piece` (bước 3, mỗi mảnh một lần chạy), `fullprint-grid-reference`, `fullprint-edit` + `rules.md`.
3. Xong khi `scores` (white, split, reference, fit) đều đạt; xem `print_review` bằng mắt, đừng chỉ tin điểm.

Thư viện design (bước 4) ban đầu trống: tải design lên ở bước 4, hoặc `POST /print-designs`.

## 6. Đọc trước khi sửa code

- `AGENTS.md`: lệnh, quy ước ngắn.
- `docs/ghi-chu-agent.md`: kiến thức tích luỹ, **quyết định của người dùng (đừng đề xuất ngược lại)**, những hướng
  đã thử và bỏ. Đọc trước khi làm bất cứ thay đổi thuật toán nào.
- `docs/README.md`: hướng dẫn chi tiết luồng sản phẩm, REST, MCP.

## Bẫy đã gặp

- `jobs/` không nằm trong git (ảnh mẫu, lưới, nhật ký, secrets). Muốn mang mẫu cũ sang thì chép riêng
  `jobs/aop/templates/<id>/` (mỗi mẫu vài trăm MB).
- Template in mới hoặc cập nhật: `.venv/bin/fullprint print-template <file.psd> --root jobs/aop`
  (mũ: `fullprint print-template "size area.png" --kind cap --root jobs/aop`). PSD gốc không có trong repo.
- File cờ `.cache/aop_gold_split` bật các test chẩn đoán `tests/test_zz_gold*` (chậm, cần dữ liệu gold): máy mới
  không có file này thì chúng skip.
- MCP client hết giờ ở ~100 s: chờ job bằng `jobs_wait` nhiều lần (mỗi lần ≤ 55 s), giữ id job, đừng gọi lại job.
- `ruff` không có trong dependencies: không tự cài, báo là chưa chạy.
- Cổng 8090 đã bận: `lsof -i :8090`; dùng cổng khác thì sửa cả `.mcp.json` và `agent.mcp_url` trong cài đặt.
- Thử nghiệm thì chạy server thứ hai (cổng 8093…) với `--root` là bản chép dữ liệu ở `/tmp/...`, đừng ghi thử
  lên `jobs/aop`.
