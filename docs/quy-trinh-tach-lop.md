# Quy trình tách lớp (AOP): kết quả tối ưu 2026-11-30 → 12-01

Mục tiêu đặt ra: mọi ảnh áo mới tách thành các mảnh với 0 lỗi. **Chưa đạt.** Tổng lỗi trên 5 ảnh gold giảm từ
22,613 xuống 14,743 (−35%), rồi đứng yên 5 vòng liền.

## Các bước dựng (fullprint/auto.py `run_paint` → fullprint/layers.py `build`)

1. **Trắng hoá**: AI biến áo thành vải trắng trơn, giữ nếp (`white.png`).
2. **Vẽ bản đồ mảnh**: Codex vẽ lại ảnh gốc thành bản đồ màu phẳng, mỗi mảnh một màu (`PAINT_PROMPT`).
3. **classify / clean**: gán màu về tên mảnh, bỏ đốm nhỏ; `close_gaps` lấp khe tối giữa tay áo và thân.
4. **align**: affine (ECC) đặt bóng áo của bản đồ lên bóng áo trong ảnh.
5. **Đường bao**: `garment_from_map`, rồi GrabCut trong dải ±24 px trên ảnh gốc. Sau đó cắt da mà GrabCut thêm vào
   (`skin_not_cloth`: so với da và vải ở gần), làm mượt 2 px, nới 1 px.
6. **snap_labels**: mọi đường biên (áo/nền, áo/tay, mảnh/mảnh) bám vào cạnh của ảnh, bán kính 12 → 6 → 3 px.
7. Chọn ứng viên (`CANDIDATES`: `snap`, `snap_band16`) bằng `quality.py`, rồi xuất mask, lưới, đường may.

Thiết lập: `AUTO_OPTS = {guide: original, edge: grabcut, edge_band: 24, smooth: 2.0, grow: 1, snap: [12, 6, 3],
skin_local: True (mặc định), geometry: original, shading: mix, paint_on: original}`.

Cách đo: `scripts/aop_loop.py run`. Lỗi = số px sai mảnh so với gold, không tính 2 px sát đường biên của gold.
Đo offline không tốn AI: `AOP_GOLD_EVAL=1 AOP_GOLD_ROOT=<project> .venv/bin/pytest -q -s tests/test_zz_diag.py`.

## Lỗi theo ảnh, theo vòng (jobs/aop/_loop/state.json)

| Ảnh | Loại ảnh | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---|---|---|---|---|---|---|
| 69f8da3f904f | hoodie đen, nền tối | 3,857 | 3,857 | 3,857 | 3,857 | 3,857 | 3,857 |
| 9129f3083542 | áo phông trắng, tường be, tay rám, tóc trên vai | 12,794* | 5,318 | 5,318 | 5,318 | 5,318 | 5,318 |
| b9b86f833b35 | hoodie đỏ, nền xám | 2,267 | 2,267 | 2,267 | 2,267 | 2,267 | 2,267 |
| cfe02355dcb4 | sweatshirt trắng, nền trắng | 1,490 | 1,490 | 1,490 | 1,490 | 1,490 | 1,490 |
| dfe27ac5d768 | áo xám heather, dây chuyền | 2,205 | 1,811 | 1,811 | 1,811 | 1,811 | 1,811 |
| **Tổng** | | **22,613** | **14,743** | 14,743 | 14,743 | 14,743 | 14,743 |

\* V1 của 9129 đo với gold cũ, trước khi sửa gold (xem dưới).

## Cái gì sửa cái gì (giữa V1 và V2)

| Thay đổi | Ảnh | Lỗi |
|---|---|---|
| Sửa gold 9129: bỏ 7,652 px cạp quần jeans ở gấu áo, bị tô nhầm là thân áo. Màu jeans, ảnh phóng to rõ khuy và đỉa quần. Bản cũ: `labels.before-hemfix.png` | 9129 | 12,759 → 5,889 |
| Quy tắc da theo màu ở gần (`layers.skin_not_cloth`): vải bóng cạnh tay, ánh ấm, không còn bị coi là da. Mẫu màu da chỉ lấy từ vùng da xa vải | 9129, dfe2 | 5,889 → 5,280; 2,205 → 1,811 |

Từ V3 đến V6 không có thay đổi nào giữ lại, vì mọi thử nghiệm đều không giảm lỗi khi đo offline:
- Đổi snap: tách đường bao với đường may, đổi `eps`, đổi bán kính: ±1%. Bỏ snap: tệ hơn (+3.8k).
- `refine_seams` (đường may bám nét theo đường đi ngắn nhất): lỗi sai mảnh tăng gấp ~2.
- Bỏ bước align: 9129 sai mảnh tăng, thiếu giảm, không lợi.
- Dịch cả bản đồ mảnh vài px: nếu biết đúng hướng thì 9129 giảm 2,652 → 699. Nhưng tìm hướng bằng nét đường may,
  trên ảnh gốc hay ảnh trắng hoá, đều chọn sai.
- Tách da/vải theo độ sáng: dải vải bóng có màu trùng da bên cạnh (L135/a135/b136 so với L144/a134/b139).

## Lỗi còn lại (14,743)

- **Sai mảnh ~11.9k (81%)**, ở mọi ảnh: đường may giữa thân, tay, cổ, gấu lệch 3–10 px. Lỗi có sẵn từ bản đồ AI vẽ.
  Nặng nhất khi đường may không nhìn thấy: đen trên đen (69f8), trắng trên trắng (cfe0, nách 9129).
- **Thiếu vải ~2.5k, chỉ ở 9129**: vải trong bóng sát cánh tay, cùng màu với da; vải lộ giữa các lọn tóc trên vai.
- **Vật mảnh phía trước**: mặt dây chuyền bị tính là áo (dfe2, ~150 px). Chưa có bước xử lý.

## Việc tiếp theo (cần người quyết)

1. Kiểm lại đường may trong gold của 69f8, cfe0 và nách/cổ 9129. Các chỗ này mới kiểm bằng mắt, có thể đang đo
   theo đáp án sai.
2. Cho AI vẽ lại vùng quanh đường may ở ô phóng to (`labels_refine repaint`, 0đ, ~45 s mỗi ảnh), rồi đo lại.
3. Thêm ảnh gold, nhất là áo màu có đường may rõ, để biết lỗi còn lại có tổng quát hay chỉ ở ảnh khó.
