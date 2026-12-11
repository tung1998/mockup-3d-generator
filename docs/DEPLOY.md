# DEPLOY: chạy fullprint trên server

Cài lần đầu trên máy cá nhân: `SETUP.md`. Tài liệu này dành cho DevOps: dựng một server dùng chung cho nhóm.

## 1. Kiến trúc

- Một tiến trình Python (FastAPI + uvicorn). Không có database: mọi dữ liệu là file trong một thư mục (`MOCKGEN_AOP_DIR`).
- Trạng thái job (bước 1/2/3, agent) nằm trong bộ nhớ tiến trình, nên **chỉ chạy 1 instance, 1 worker**. Không scale
  ngang, không đặt sau load balancer nhiều node.
- Việc nặng gọi ra ngoài qua CLI:
  - `codex` (OpenAI Codex CLI, gói ChatGPT): vẽ ảnh (áo trắng, tô mảnh, ảnh lưới tham chiếu, đường chỉ).
  - `claude` (Claude Code CLI, gói Claude): agent xem và sửa từng bước, gọi lại server qua MCP `http://127.0.0.1:<port>/mcp`.
- Tuỳ chọn trả phí (chỉ khi được duyệt): API key OpenAI / Gemini / fal.ai / OpenRouter, nhập ở trang `#/setup`.

## 2. Yêu cầu cấu hình (gửi DevOps)

| Hạng mục | Tối thiểu | Khuyến nghị | Ghi chú |
|---|---|---|---|
| OS | Ubuntu 22.04 / Debian 12, x86_64 | Ubuntu 24.04 | macOS cũng chạy được |
| CPU | 4 vCPU | 8 vCPU | numpy / OpenCV / scipy; agent chạy 2 mảnh song song |
| RAM | 8 GB | 16 GB | render bản in 6400 px, mỗi lần gọi agent là một tiến trình Node |
| GPU | không cần | không cần | gói `vision` (torch) mặc định không cài |
| Ổ đĩa | 50 GB SSD | 200 GB SSD | ~200 MB mỗi mockup (ảnh, lịch sử, phiên bản); 100 mockup ≈ 20 GB |
| Python | 3.11 (qua `uv`, script tự cài) | | |
| Node.js | 18+ | 20 LTS | để cài `codex`, `claude` |
| Mạng ra ngoài | HTTPS 443 tới `chatgpt.com`, `*.openai.com`, `*.anthropic.com`, `claude.ai`; (tuỳ chọn) `fal.run`, `*.fal.ai`, `generativelanguage.googleapis.com`, `openrouter.ai` | | không có thì không vẽ ảnh / không chạy agent |
| Mạng vào | 443 qua reverse proxy | | app chỉ lắng nghe 127.0.0.1 |
| Domain + TLS | 1 subdomain, chứng chỉ (Let's Encrypt) | | ví dụ `mockup3d.<công ty>` |
| Tài khoản | 1 user hệ thống `fullprint`, không root | | |

Thời gian một mockup từ đầu tới cuối: 8–15 phút, phần lớn là chờ Codex/Claude.

## 3. Cài

```bash
sudo useradd -m -s /bin/bash fullprint
sudo -iu fullprint
git clone git@ssh.bitbucket.org:senprints/mockup-ai-generator-3d.git app
cd app
MOCKGEN_AOP_DIR=/srv/fullprint/data scripts/setup.sh --no-test   # tạo .venv, chép seed/aop vào thư mục dữ liệu
npm i -g @openai/codex @anthropic-ai/claude-code                 # hoặc cài global bằng root
```

Thư mục dữ liệu `/srv/fullprint/data` thuộc user `fullprint`, nằm trên ổ có backup.

## 4. Đăng nhập Codex / Claude (một lần, cần người có tài khoản)

Hai CLI đăng nhập bằng gói ChatGPT / Claude của công ty (không có API key, không tốn thêm tiền).
Server không có trình duyệt, nên làm một trong hai cách:

1. SSH vào bằng user `fullprint`, chạy `codex login` và `claude`, làm theo hướng dẫn đăng nhập trên màn hình (mở link
   trên máy mình, dán mã lại).
2. Đăng nhập trên máy cá nhân rồi chép thư mục cấu hình đã đăng nhập (`~/.codex`, `~/.claude`) sang
   `/home/fullprint/` (quyền 700). Đây là thông tin đăng nhập: không đưa vào git.

Kiểm tra (server đang chạy, token ở mục 5):

```bash
curl -s -X POST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8090/settings/test/codex
curl -s -X POST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8090/settings/test/claude
```

## 5. Chạy bằng systemd

Server trên địa chỉ khác 127.0.0.1 bắt buộc có token (`MOCKGEN_AOP_TOKEN`); mọi request phải gửi
`Authorization: Bearer <token>` (trên trang web: nhập vào ô token ở thanh trên cùng). Không dùng `--reload` trên server.

`/etc/fullprint.env` (quyền 600, chủ `fullprint`):

```
MOCKGEN_AOP_DIR=/srv/fullprint/data
MOCKGEN_AOP_TOKEN=<chuỗi ngẫu nhiên dài, ví dụ: openssl rand -hex 32>
```

`/etc/systemd/system/fullprint.service`:

```ini
[Unit]
Description=fullprint mockup server
After=network-online.target

[Service]
User=fullprint
WorkingDirectory=/home/fullprint/app
EnvironmentFile=/etc/fullprint.env
Environment=PATH=/home/fullprint/app/.venv/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/fullprint/app/.venv/bin/fullprint serve --host 127.0.0.1 --port 8090 --read-root docs/samples
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`PATH` phải chứa thư mục có `codex`, `claude`, `node` (kiểm `which codex`). Bật: `sudo systemctl enable --now fullprint`.

## 6. Reverse proxy (nginx)

Job dài, MCP và log agent dùng luồng (streaming): tắt buffer, timeout dài, cho phép ảnh tải lên lớn.

```nginx
server {
    listen 443 ssl http2;
    server_name mockup3d.example.com;
    # ssl_certificate ... (certbot)

    client_max_body_size 100m;
    location / {
        proxy_pass http://127.0.0.1:8090;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
```

App: `https://mockup3d.example.com/app`.

## 7. Vận hành

- Cập nhật: `cd ~/app && git pull && .venv/bin/pip install -e . -q` (hoặc `uv pip install -e .`), rồi
  `sudo systemctl restart fullprint`. Không restart khi đang có job chạy (job đang dở sẽ mất).
- Log: `journalctl -u fullprint -f`. Log từng lần agent chạy: `<data>/templates/<id>/agent/`.
- Backup: thư mục dữ liệu (`/srv/fullprint/data`) hằng ngày; quan trọng nhất `print-templates/`, `print-designs/`,
  `templates/`, `prompt_rules.json`, `settings.json`, `secrets.json`.
- Bí mật: `<data>/secrets.json` (API key nhập ở `#/setup`, quyền 600), `/etc/fullprint.env`, `~/.codex`, `~/.claude`.
  Không commit, không chép vào ticket.
- Giới hạn gói: Codex / Claude có hạn mức theo tài khoản; hết hạn mức thì job báo `usage_limit_reached`, chờ hạn mức
  hồi lại (không tự chuyển sang API trả phí).
- Healthcheck: `curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8090/print-templates` (200).

## 8. Docker (cách gọn nhất)

Repo có sẵn `Dockerfile`, `docker-compose.yml`, `docker/entrypoint.sh`. Một container, một tiến trình (xem mục 1):
không chạy nhiều replica.

```bash
git clone git@ssh.bitbucket.org:senprints/mockup-ai-generator-3d.git && cd mockup-ai-generator-3d
echo "MOCKGEN_AOP_TOKEN=$(openssl rand -hex 32)" > .env        # giữ bí mật
mkdir -p data auth/codex auth/claude && sudo chown -R 1000:1000 data auth
docker compose up -d --build
```

- Image: Python 3.11 + Node 20 + `codex` + `claude`, chạy user `app` (uid 1000). Lần chạy đầu tự chép dữ liệu khởi tạo
  (template in, quy tắc prompt) vào `./data`, không ghi đè.
- Cổng: `127.0.0.1:8090`, nginx (mục 6) đứng trước.
- Volume: `./data` (toàn bộ dữ liệu, backup), `./auth/codex`, `./auth/claude` (đăng nhập, bí mật).
- Đăng nhập (một lần, người có tài khoản ChatGPT / Claude làm):
  ```bash
  docker compose run --rm -it --entrypoint codex fullprint login
  docker compose run --rm -it --entrypoint claude fullprint
  ```
  hoặc chép `~/.codex`, `~/.claude` đã đăng nhập từ máy cá nhân vào `auth/codex`, `auth/claude`.
- Kiểm tra: `docker compose ps` (healthy), rồi
  `curl -s -X POST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8090/settings/test/codex` (và `.../claude`).
- Cập nhật: `git pull && docker compose up -d --build` (job đang chạy sẽ mất: chọn lúc rảnh).
- Agent trong container gọi lại MCP của chính server qua `127.0.0.1:8090` kèm token (server tự đưa token cho agent).
- Codex chạy agent ở chế độ sandbox read-only (Landlock/seccomp của Linux). Nếu log báo lỗi sandbox trong container,
  thêm `security_opt: [seccomp:unconfined]` cho service (chỉ khi cần).
