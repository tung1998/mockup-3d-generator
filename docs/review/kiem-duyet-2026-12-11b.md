# Kiểm duyệt 2026-12-11b: soát lại bản sửa col_form

Phạm vi: chỉ đọc, không sửa code, mẫu hay template, không gọi AI.

- Code: so `fullprint/checks.py`, `printfile.py`, `service.py` của Trợ lý với bản ở project. Bản đã chạy trên server 8090 trùng code này (`checks.py:579-592`, `printfile.py:1807-1809`), nên số MCP `grid_check` / `print_review` dưới đây là số của code mới.
- Script đo đủ mọi thân + lưới người làm trong `versions/`: `.cache/kd1211b/diag.py` (chạy trên bản chép ở `/tmp/kd1211b/root`). Script **chưa chạy** vì `.venv/bin/python` cần người duyệt (đề xuất `act_01m9hdce1b9veb1pssz8kxkgqr`). Bảng mục 2 là mẫu 18 thân đo bằng MCP.

## 1. Các lỗi của bản review trước: **FAIL** (đã sửa 3 lỗi, còn 2 lỗi major mở)

| # | Lỗi cũ | Tình trạng | Bằng chứng |
|---|---|---|---|
| A1 | `col_form` bỏ qua `us`/`vs` | **Đã sửa** | `checks.py:570` đọc `grid_st` qua contextvar `printfile.grid_spacing`. `service.grid_check:1491` bọc `_spaced`; `scores` đi qua `self.grid_check` (`service.py:1690`). Test `test_col_form_reads_the_saved_spacing…` phần `us` fail trên code cũ. Còn sót (minor): `row_even` (`checks.py:516`) vẫn không đọc `vs`. |
| A2 | Túi / dây / tay làm sai số đo | **Chưa đủ (major)** | Chỉ lấy đoạn liền dài nhất, nhưng ở hàng có túi, đoạn đó **kết thúc ở mép túi**: một "sườn" là ô giữa thân. Số đo: hoodie có túi chỉ đo được **5 hàng**, ra gen0023e6cd6c F **1.03** (bị báo "thân in phẳng") và 69f8c0de0003 F **0.84**. Thân không túi đo được 14 hàng, ra 0.58–0.73. Phần "gap" của test (`test_body_form.py:92-95`) **vẫn đạt trên code cũ** (lưới phẳng ghép ô nào cũng phẳng), nên không phải test hồi quy. |
| A3 | Câu hướng dẫn `grid_reset` cho lưới máy | **Đã sửa** | `checks.py:754-755` nêu cả hai trường hợp (lưới đã lưu / lưới máy). |
| A4 | Ngưỡng 0.9 | Xem mục 2 | |
| A5 | `ramp=None` bật unwrap toàn phần | **Đã sửa** | `printfile.py:1808`: thoái hoá thì giữ `wphoto = photo`. **Chưa có test** (minor). |
| A6 | Thân xoay ~20° | Mở | Không đổi. |
| A7 | Gấu bị khung cắt | Mở | `checks.py:563-565` vẫn kẹp nút ngoài ảnh. |
| A8 | `grid_auto` không đo `col_form` | **Mở (major)** | `service.py:1767`: B vẫn `body=front` (False). `:1787` và `:1800` (snap, cover) gọi `grid_check` không có `body`. Một lượt snap làm phẳng cột sườn vẫn được giữ, chỉ bị bắt nếu điểm cuối thấp hơn ở `kept_previous`. |
| A9 | Test thiếu | Mở | Không có ca B, hoodie / túi, gấu bị khung cắt, `ramp=None`, hay `us` đi qua `Service.grid_check`. |

**Lỗi mới, kéo theo bản sửa (major):** bốn lưới 15×19 lưu từ trước BODY_CYL giờ trượt bước fit vì `col_form`:

| Mẫu | `col_form` | Điểm fit | Số hàng đo |
|---|---|---|---|
| gen0031a3bbb3 F | 1.06 | 74 | 7 |
| gen0009f7f25e F | 1.06 | 61 | 7 |
| cfe0c0de0004 F | 1.28 | 59 | 4 |
| gen00229ca004 F | 0.98 | 81 | 4 |

- Câu báo lỗi đúng (`grid_reset`), nhưng chưa ai chạy.
- Cần `grid_reset` hoặc `grid_auto` các lưới đó, hoặc ghi chú rằng điểm tụt là do bộ đo mới, không phải do mẫu xấu đi.
- `grid_auto` vẫn lưu lưới 15×19 (`service.py:1758`), trong khi lưới máy mặc định của F/B là 30×38. Với 15 cột, mỗi sườn chỉ có 1 ô.

## 2. Ngưỡng `col_form`

Số đo bằng MCP `grid_check` (code mới):

| Loại lưới | Mẫu | Ratio | Số hàng | Ghi chú |
|---|---|---|---|---|
| Lưới máy, thân trơn | gen0058441f8e F | 0.60 | 14 | |
| | dfe2c0de0006 F | 0.60 | 14 | 100 điểm |
| | gen0034526408 F | 0.58 | 14 | 100 điểm |
| | gen002087b5c5 B | 0.61 | 14 | 100 điểm |
| | gen001258ec7b B | 0.58 | 14 | 100 điểm |
| | gen003053bf39 B | 0.73 | 14 | |
| | gen0014c8be54 F | 0.59 | 7 | tay khoanh |
| | 65 thân F/B (ghi chú của Trợ lý, `printfile.py:1690`) | 0.52–0.77 | | |
| Lưới người làm | gen0040b58969 F | **0.29** | 13 | 96 điểm |
| | gen00432ed121 F | 0.44 | 8 | |
| | gen004913fb59 F | 0.55 | 14 | |
| | gen0035841e32 F (60×76) | 0.67 | 27 | |
| Phẳng (cần báo) | 4 lưới 15×19 lưu từ trước | 0.98–1.28 | 4–7 | xem bảng mục 1 |
| | gen0059a75e75 B (hoodie mặt sau, lưới máy) | 0.99 | 14 | |
| Không tin được (túi) | 69f8c0de0003 F | 0.84 | **5** | hoodie |
| | gen0023e6cd6c F | 1.03 | **5** | hoodie |

**Đề xuất:**

- **Cận trên: 0.85.**
  - Trên mức cao nhất của lưới tốt (máy 0.77, người 0.67), có biên 0.08.
  - Dưới mức thấp nhất của lưới phẳng (0.98), có biên 0.13.
  - 0.9 hiện tại cũng tách được hai nhóm trong mẫu này, nhưng sát hơn.
  - 0.8 (tôi đề xuất trước đây) quá sát mức 0.77 của lưới máy.
- **Cận dưới: chưa đặt ngưỡng trượt.** Lưới tốt thấp nhất là của người làm, 0.29. Hình trụ nhìn thẳng tới tận viền bóng áo cho khoảng 0.19 (12% ô ngoài cùng ứng với θ 68–90°, cos trung bình ≈ 0.19, ô giữa ≈ 0.95). Có thể báo nhẹ (không trừ điểm) khi < 0.2, cho tới khi gặp một lưới bóp thật.
- **Điều kiện số hàng:** khi số hàng đo < 8, hoặc có hàng bị cắt đoạn, trả "không đo được" chứ đừng đưa ra phán quyết. Hai số 5 hàng ở trên là số không tin được.
- Chốt ngưỡng sau khi script `diag.py` chạy xong, vì nó đo đủ mọi thân, so cả bản cũ với bản mới và đếm hàng bị cắt.

## 3. gen0058441f8e F `shoulder_wing` 0.088: **cánh chim là lỗi thật, không phải báo nhầm**

Bằng chứng từ `print_review` và `grid_check`, hộp [180,420,960,800]:

1. **Đường hàng dưới F28/F32 vồng lên ở hai đầu.** Đường này ở y ≈ 590 sát bo cổ và lên y ≈ 568 ở nách, cả hai bên. Trong khi đó đường vai lại dốc xuống: y ≈ 505 ở đầu cổ, y ≈ 545 ở đỉnh vai.
   - Ô F28/F32 thành cái nêm: ~70 px sát cổ, ~20 px ở nách, tỉ lệ ≈ 0.3.
   - Trên template, F28 ở nách còn khoảng 2/3 chiều cao ở cổ (đỉnh vai thấp hơn điểm cổ ~100 px canvas). Nhìn thẳng, mặt trên vai (gần cổ) phải bị co nhiều hơn mặt trước vai (ở nách). Vậy tỉ lệ trên ảnh phải ≥ tỉ lệ template, không thể bằng một nửa.
2. **`print_review` thấy vết bóp đúng ở mũi nêm, cả bốn góc vai:** 168, 122, 119 và 75 px (hộp [849,539,882,568], [241,536,265,559], [834,568,857,599], [249,561,277,587]). Đây là bộ đo độc lập với `shoulder_wing`.
3. **Không thể giải thích bằng phối cảnh.** Đường hàng ngực (F52–F56, y ≈ 745–760) nằm ngang, tức máy ảnh ngang ngực, nên không có độ vồng hình chữ U nào do nhìn từ trên xuống. Bộ đo cũng đã trừ độ dốc của hàng ngực.
4. **Lưới người làm không có cánh chim:** `shoulder_wing` = 0.000 ở gen0040 F, gen0043 F, gen0049 F và 0.026 ở gen0035 F.
   - Lưới máy: gen0058 0.088, gen0023 0.098, gen0031 0.066 (bị báo); dfe2c0 0.054, gen0034 0.055 (chưa tới ngưỡng 0.06).
   - Lưới máy hay ra 0.05–0.10, nên ngưỡng 0.06 có thể còn lỏng. Đừng hạ ngưỡng trước khi soi ảnh của dfe2c0 / gen0034.
5. **Nguồn lỗi:** không phải BODY_CYL (tắt nó vẫn ra 0.082). Lỗi nằm ở cách lưới máy xếp vai (`_level_runs` / `SHOULDER_BY_ROW`): đầu ngoài của các hàng vai bị ghim lên đỉnh vai.

**Mức độ:** blocker cho gen0058 F (fit 77). Lỗi này chung cho lưới máy thân trước, không riêng mẫu này.

## Sửa gì trước

1. `col_form`: chỉ tính sườn ở đầu đoạn chạm viền ngoài áo, bỏ đầu chạm túi, dây hay tay. Số hàng < 8 thì trả "không đo được". Thêm test có lưới hình trụ + lỗ túi, test này phải fail trên code cũ.
2. Cận trên 0.85, chưa đặt cận dưới. Chạy `diag.py` để chốt.
3. `grid_auto`: đo `col_form` cho cả B và cho các lượt snap/cover. Thêm test cho `ramp=None`.
4. `grid_reset` / `grid_auto` bốn lưới 15×19 cũ, hoặc ghi chú vì sao điểm tụt.
5. Lưới máy vai (cánh chim): sửa cách đặt đầu ngoài hàng vai.
