# Ghi chú cho agent (kiến thức tích lũy, chuyển từ mockup-generate ngày 2026-12-02)

Đọc trước khi làm việc trong repo này. Đường dẫn cũ `mockgen/aop/` → `fullprint/`, `docs/aop/` → `docs/`.

## Chạy, kiểm tra
- Server: `.venv/bin/fullprint serve --port 8090 --root jobs/aop --read-root docs/samples` (tiến trình office `fullprint-8090`; log tay ở `/tmp/aop/serve8090.log`). Sửa code Python xong phải restart mới thấy.
- Test: `.venv/bin/pytest -q`. Diag gold (opt-in): `AOP_GOLD_EVAL=1 .venv/bin/pytest -q -s tests/test_zz_diag.py`.
- Server thử nghiệm: chạy cổng khác (8093…) với `--root` là bản chép dữ liệu ở `/tmp/aop/...`, đừng ghi thử lên `jobs/aop`.
- ruff chưa cài trên máy: không tự cài, báo là chưa chạy.
- Hỏi trước khi gọi AI trả phí. Codex là 0đ (cache theo ảnh + prompt ở `.cache/codex`).
- GitHub: remote `github` = `git@github.com:tung1998/mockup-generate-fullprint.git`, cần người dùng tạo repo trống trước khi push. Không push main từ shell.

## Luồng sản phẩm (app `/app`, 4 bước)
1. **Chuẩn hoá: lớp áo + shadow**: AI làm áo trắng (40–60 s), bóng sáng tối = `shadow.png` (đen, Multiply) + `highlight.png` (trắng, Screen), lấy từ áo trắng nên đổi màu áo vẫn giữ nếp. Shadow áo nỉ đỏ nhạt là do chuẩn theo vùng sáng nhất, đừng tự tăng độ đậm.
2. **Tách mảnh**: AI tô bản đồ mảnh (45–60 s), máy dựng mảnh vài giây. Trình sửa mảnh mặc định: Mượt viền tắt, Lớp màu 30%, nền "Ảnh áo trắng"; ảnh mảnh cắt từ áo trắng (người dùng chốt, đừng đề xuất lại ảnh gốc làm nền mặc định). Công cụ pixel: B bút, E tẩy, G đổ, I/Alt hút, O viền, [ ] cỡ bút, Ctrl+Z.
3. **Ghép template** (`static/fitgrid.js`): mỗi mảnh: nền là phần của `structure.jpg` (bị lưới uốn), trên là `layers/<piece>.png` (trong suốt, viền đỏ), kéo node cho khớp. Lưu ở `Layer.printGrid` {kind, cols, rows, points = px ảnh}; API `GET|PUT /templates/{id}/print-grid/{piece}` (`{reset:true}` bỏ), lưu xong publish. Render ưu tiên printGrid (`printfile.grid_map`), không có thì `fit_map`. Lưới mặc định = `printfile.auto_grid`.
4. **Thiết kế**: thả design từ thư viện vào khung template; "Mockup cùng template" áp cho mọi mockup cùng printKind.

## Quyết định của người dùng (đừng đề xuất ngược lại)
- Template in **chỉ là cấu trúc**: `jobs/aop/print-templates/<tee|sweat|hoodie>/` (spec.json, seams/grid/guide.png, structure.jpg), không chứa design. Design là thư viện riêng `jobs/aop/print-designs/` (API `/print-designs`, nguồn render `print-design:<id>`). Mẫu trong PSD vào thư viện với id `<kind>-psd-sample`. Nhập PSD: `fullprint print-template <psd...> --root jobs/aop`; PSD gốc ở `jobs/aop/_psd/`.
- Mỗi mockup **cố định một template** (printKind hoặc đoán theo mảnh); bước 3, 4 không có ô chọn template.
- Ghép template do **máy/AI làm**, người dùng không phải kéo tay; agent chỉnh qua API print-grid.
- Chạy ngầm như một "run" của mockup2d là hướng mong muốn (chưa làm).
- Không dùng mặt nạ nhị phân áo/không áo cho mép mềm; mép pha màu (tóc, viền sáng) cần mép alpha (chưa làm).
- Hình thiết kế từng mảnh phủ kín từ góc trái-trên; chưa có thanh to/nhỏ/xoay cho từng mảnh, chỉ thêm khi được yêu cầu.
- Vòng tối ưu AOP chạy liên tục, không dừng chờ duyệt; giữ hướng khi lỗi giảm và ảnh không xấu hơn (nhìn ảnh, không chỉ xem điểm); 2 vòng không giảm thì đổi hướng; tối đa 40 vòng. Workflow `toi-uu-tach-lop`.

## Kỹ thuật đã biết
- Ghép tự động (`printfile.fit_map`): khớp từng hàng hai mép mảnh trải phẳng (mesh rest) với đường may template bằng đa thức bền vững; chiều dọc giữ theo khung (khớp cả dọc làm lưới gợn sóng, đã bỏ). Tay áo lấy 50% giữa (nửa trước). Hạn chế: hàng trên của lưới tay áo dồn về một điểm (đầu tay hẹp), phải kéo tay.
- Render printFile: design thu về 6400 px rộng và nhớ (`_memo` "printDesign"); mockup đầu ~1.2 s, sau ~0.2 s.
- Shading theo mô hình `_sh` 2D: base = phân vị 99 độ sáng, sheen nhỏ (`segment.py`); base cũ 70 làm phẳng nếp và lem trắng.
- Tô bản đồ mảnh trên **ảnh gốc** (AUTO_OPTS paint_on=original); tô trên ảnh trắng lệch 15–20 px ở tay/bo. Sau đó `layers.snap_labels` (guided filter 12→6→3), không chạy soft_skin_edge sau đó.
- `quality.py` chỉ đo bóng áo, từng chọn nhầm bản xấu hơn: luôn nhìn overlay bằng mắt.
- `close_gaps` (layers.py) chỉ lấp khe tối giữa thân và tay khi ảnh gốc là màu vải; thấy tường thì để mở.
- `skin_not_cloth`: mẫu da chỉ lấy từ vùng cách vải >~1% cạnh ảnh; tắt bằng `skin_local: False`. Vải tối cạnh tay (9129) vẫn bị coi là da (chỉ cứu ~108/1600 px). `skin_trust_map` mặc định tắt, chưa đo.
- `pixels.repaint_borders` (min_shift=6, band=3): offline 14,743 → 11,671 trên 5 ảnh; ô AI gọi song song 6 (`AOP_TILE_WORKERS`), vòng có AI mới ~7–8 phút.
- Viền trắng quanh vật che trên caro là do mảnh in lấy màu nền ngoài khuôn; đã sửa trong render.py.
- Lag trên Retina: mỗi khung hình chỉ vẽ lại một lần; khi báo lag, đo đúng bước đang lag trước.

## Đã thử, đừng thử lại
- SAM 2 cho tách mảnh: kém hơn (không thấy đường may cùng màu vải, co viền 3–6 px). `scripts/aop_sam.py` chỉ để tham khảo.
- Dịch cả bản đồ mảnh theo độ dịch tối ưu: không suy ra được độ dịch từ ảnh.
- Vẽ lật gộp (max_gap 6, 12): không cải thiện tổng.
- Coi vết tối là đường may để sửa gold: 10–28% điểm tối nằm sát đường gold, không phải bằng chứng.

## Gold và đo lỗi
- Gold ở `jobs/aop/_gold/<id>/labels.png`; chính gold lệch 10–15 px ở vài chỗ (b9b8 đường tay, áo nỉ đỏ). 69f8 và cfe0 chỉ kiểm bằng mắt: kiểm pixel trước khi tin số lỗi.
- Đo offline không gọi AI: `layers.build` trên `_gold/<id>` + paint đã lưu `jobs/aop/_loop/work/templates/<id>/paint.png`, `compare()` trong `scripts/aop_loop.py` (~3.5 s/ảnh). Ghi chú hướng đã thử: `jobs/aop/_loop/notes.md`.
- Dây chuyền ở dfe2 nằm ngoài áo là do gold vẽ như viền chấm, không phải lỗi build.
- Soát tay từng áo: đặt ảnh thật cạnh bản caro in thử, soát hết viền, sửa chỗ lệch, lưu ảnh trước/sau (`docs/review/`).

## Công cụ MCP cho agent (sửa mảnh)
- 7 tool: `aop_issues`, `aop_view` (PNG không nén, thước, đổi nền gốc/trắng/AI tô/alpha/in thử, `defects: true`), `aop_pixels`, `labels_edit` (đa giác, `match` theo màu, `grow`), `labels_refine` (snap | grabcut | repaint), `labels_undo` (30 bước), `labels_apply` (dựng lại không gọi AI). REST `/templates/{id}/pixels/*`, `/labels/*`. MCP ở `http://127.0.0.1:8090/mcp`.
- Quy trình: soi bằng `aop_view` (bộ đo hay báo nhầm tường be cạnh vải trắng trong bóng, nên luôn nhìn), tách khe tường bằng `labels_edit` + `match`, bo tay/khe ngón dùng `labels_refine` grabcut từng mảnh nhỏ, lấn da 2–3 px thì `labels_undo` tô lại, xong `labels_apply`. Đọc thước: 1 px ảnh = scale px hiển thị, lệch 30.
- `labels.png` (0 none, 1+ chỉ số NAMES) là nguồn chuẩn; `Auto.from_labels` dựng lại mảnh/đường may/ánh sáng không cần AI.

## Hướng đã đề xuất, chờ người dùng
- Tự nếp theo model AI: bản in toàn thân mới chỉ có lớp shading nhẹ; đề xuất đưa 3 lớp (Depth Anything, khuôn thân người…) vào trước, Sapiens để sau. Chờ người dùng đồng ý.
- Một kiểu "run" AOP chạy ngầm (worker, trạng thái, lưu trữ) như mockup2d.
