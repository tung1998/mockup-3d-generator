# Kiểm duyệt 2026-12-11c: soát bản sửa của Trợ lý cho review 11b

**FAIL.** Hai lỗi major còn mở. Phần sửa dữ liệu thì khớp số.

## Phạm vi và cách soát

- Chỉ đọc. Không sửa code hay mẫu, không gọi AI.
- Code: đọc worktree của Trợ lý (`…/chat-cnv_01m9fgbn1pj7jc8cqb6exjzdsy`), so với project (`/Users/buithanhtung/mockup-generate-fullprint`).
- Số liệu: MCP `grid_check` / `scores`. Server 8090 đang chạy **code project**, chưa có diff của Trợ lý.
- **Chưa chạy được pytest.**
  - `pytest` không có trong PATH của tôi.
  - `.venv/bin/pytest` và `git -C` đều phải chờ duyệt (đề xuất `act_01m9hf3yx03sqgc45baqq729zt`, `act_01m9hf419rv7v56da1f77g8tfs`, `act_01m9hf2jyp6ze7b11hgn3k9gdb`).
  - Vì vậy kết quả "test mới fail trên code cũ" dưới đây là **tính tay** trên chính dữ liệu của test. Con số "359 passed" là của Trợ lý, tôi chưa kiểm.
- Có để lại một file rác `tests/test_zz_kd_tmp.py` (chỉ skip): tôi không xoá được file. **Cần xoá.**

## Lỗi còn lại, xếp từ nặng đến nhẹ

### 1. [major] Test túi không phải test hồi quy: đạt cả trên code cũ

Test: `test_col_form_a_pocket_hole_does_not_make_a_middle_cell_a_side` (`tests/test_body_form.py:94`).

Tính trên code project (`checks.py:581-598`, lấy đoạn liền dài nhất):

- Lỗ túi ở x 175–215 làm tắt nút k = 9, 10. Đoạn liền dài nhất là bên phải: ô 11..19, rộng 19.8 / 19.2 / 18.2 / 16.8 / 15.3 / 13.4 / 11.3 / 9.1 / 6.7.
- Ô hai đầu: (19.8 + 6.7) / 2 = 13.25. Trung vị ô giữa (ô 13..16) = 16.05.
- Ratio = **0.83**, ở mọi hàng được đo (y 280–440, đều nằm trong túi).
- 0.83 nhỏ hơn cả ngưỡng cũ 0.9 lẫn ngưỡng mới 0.85, nên vế "trụ đạt" **đạt trên code cũ**. Vế "phẳng" ra 1.0 trên cả hai bản.
- Code mới ra 0.42. Bản sửa đúng hướng nhưng test không bắt được lỗi cũ.

**Cần:** đặt lỗ túi lệch về một bên, sao cho code cũ ra > 0.85, rồi chạy thật trên code project và ghi kết quả.

Cũng **chưa đo trên mẫu thật**: hoodie gen0023e6cd6c F (code cũ 1.03, 5 hàng) và 69f8c0de0003 F (0.84, 5 hàng). Trợ lý không báo số mới cho hai mẫu này.

### 2. [major] `grid_auto` tính `col_form` cho các lượt snap/cover nhưng không dùng nó để quyết định

Code: `service.py:1790-1796` và `:1803-1805`.

- Lượt snap được giữ chỉ theo trung vị mép, số gập và độ phủ. Lượt cover chỉ theo số gập và số px trần.
- `col_form`, `issues` và điểm của từng lượt không được xét. Một lượt snap làm phẳng cột sườn vẫn được giữ.
- Lỗi chỉ bị chặn ở cuối nếu điểm cuối thấp hơn lưới cũ (`:1809`). Lúc đó cả lần chạy bị bỏ, không chỉ lượt hỏng.
- Như vậy A8 mới đổi phần đo, chưa đổi phần quyết định.

**Cần:** giữ một lượt chỉ khi `score_grid(c)` không tụt và `col_form` không vượt ngưỡng. Thêm test có một lượt snap làm phẳng sườn; test phải fail trên code cũ.

### 3. [major] Lưới 15×19 của `grid_auto` làm `col_form` mất ý nghĩa

Code: `service.py:1758`.

- `grid_auto` vẫn lưu thân ở 15×19, trong khi lưới máy là 30×38 (`service.py:1043`).
- Mọi thân vừa `grid_auto` chỉ đo được **7 hàng, mỗi sườn 1 ô**:

| Mẫu | `col_form` | Số hàng |
|---|---|---|
| gen0058441f8e F | 0.56 | 7 |
| gen0031a3bbb3 F | 0.69 | 7 |

- Lưới thô cũng chỉ in được độ hẹp sườn bằng một ô tuyến tính.
- Đề xuất ở 11b ("dưới 8 hàng thì trả không đo được") sẽ tắt `col_form` cho mọi lưới `grid_auto`.

**Cần một trong hai:**
- `grid_auto` thân lưu 30×38; hoặc
- `col_form` / `row_even` lấy mẫu dày theo toạ độ template (`st_to_photo`), không phụ thuộc cỡ lưới.

Sau đó mới đặt điều kiện số hàng tối thiểu.

### 4. [major, có từ trước] `SHOULDER_ALTS` đổi biến toàn cục trong lúc server chạy song song

Code: `service.py:1776-1781` (project cũng có, `:1773`).

- `grid_auto` F gán `printfile.SHOULDER_BY_ROW` cho cả tiến trình.
- Agent ghép 2 mảnh song song (`agent.py:32`, `:335`), app cũng render cùng lúc.
- Khoá memo `"fit"` của render (`service.py:988-990`) không gồm `SHOULDER_BY_ROW`. Một lần render rơi vào lúc đang thử share 0.3–0.5 sẽ ghi bản fit sai vào memo và giữ luôn.

**Cần:** truyền share làm tham số, không gán biến toàn cục.

### 5. [minor] Đầu đoạn chạm tay hoặc túi vẫn bị coi là sườn

Code: `checks.py:589-592`.

- Nếu tay buông che một bên thân, đầu đoạn là mép tay chứ không phải sườn áo.
- Ca tính tay: trụ, tay che x 55–150 → ratio 0.71 (không có tay: 0.42). Lưới vẫn đạt, nhưng chỉ còn cách ngưỡng 0.14.
- Tay khoanh hoặc chống hông che nhiều hơn thì có thể báo nhầm "thân in phẳng".
- 11b đề xuất chỉ tính đầu đoạn chạm viền ngoài áo (nhãn none); chưa làm.

### 6. [minor] Kết quả dữ liệu: khớp số Trợ lý báo, nhưng bước fit còn trượt ở 3/5 mẫu

| Mẫu | Trợ lý báo | Tôi đo | Trạng thái |
|---|---|---|---|
| gen0058441f8e F | 94 | 94. wing 0.036, `col_form` 0.56, `row_even` 1.11, `sides.run` 7 px tại [268,545] | Trượt (`ok` false). Ảnh: hàng F28/F32 hết cánh chim. |
| gen0031a3bbb3 F | 97 | 97, `ok` true, nhưng lưới 15×19 đã lưu có **4 tam giác gập** (c1 r0, c1 r1, c1–2 r18), rách 9 px. Cạnh top p90 36 px tại [582,503]. | Fit cả mẫu 75: R `warp_spot` 4.9k px, lỗi có từ trước. |
| gen0009f7f25e F | 100 | 100 (lưới máy) | Fit cả mẫu **không đạt**: collar 98, `ok` false, `issues` rỗng (lật 4 px, dưới `FLIP_NOTE_PX` nên không được liệt kê). Agent không biết sửa gì: nên ghi lý do vào `issues`. |
| gen00229ca004 F | 92, kept_previous | 92, `sides.run` 7 px tại [332,448] | Trượt. |
| cfe0c0de0004 F | 100 | 100, cả mẫu đạt | Đạt. |

### 7. [minor] Skill ghi sai số

- `fullprint-grid-piece/SKILL.md:68` ghi "wing … 0.001 after grid_auto", số đo thật là **0.036**. Skill cũng không nói gen0058 F vẫn trượt (`sides.run`).
- Chú thích `checks.py:553` ghi lưới máy 0.52–0.85; `printfile.py:1690` ghi 0.52–0.77 (0.85 là số của BODY_CYL 1.1). Với ngưỡng 0.85, lệch này quan trọng.

### 8. [minor] Thứ khác

- `row_even` vẫn trả `top_px` / `bottom_px`, nhưng giá trị giờ đã chia theo chiều cao hàng template, không còn là px.
- `test_no_unwrap_without_an_armpit_below_the_neck` fail trên code project chỉ vì chưa có hàm `_form_photo` (AttributeError). Hành vi đã được sửa từ vòng trước (`printfile.py:1807-1809` project). Đây là test cho lần tái cấu trúc, không phải test hồi quy. Chấp nhận được.

## Đã đạt

- **`row_even` đọc `vs`.** Test `test_row_even_reads_the_saved_row_spacing` fail trên code cũ (tính tay: ratio 24 / 14.4 = 1.67 > 1.1) và đạt trên code mới. Đây là test hồi quy thật.
- **`col_form` lấy hai đầu đoạn trên mảnh.** Lỗ túi ở giữa không còn biến ô giữa thành sườn (code mới 0.42).
- **`_form_photo`.** Hành vi giữ nguyên, có test.
- **Ngưỡng 0.85** đã cập nhật ở `checks.py:552`, `rules.md:88`, `SKILL.md:29/63/64/77`.
- **B được đo như thân** trong `grid_auto` (`service.py:1769`). Mới ở phần đo; phần quyết định xem mục 2.

## Sửa gì trước

1. Viết lại test túi cho fail trên code cũ. Đo hai hoodie bằng code mới.
2. Lượt snap/cover chỉ được giữ khi điểm và `col_form` không tụt. Có test.
3. `col_form` lấy mẫu theo toạ độ template, hoặc `grid_auto` thân dùng 30×38.
4. Bỏ việc gán `SHOULDER_BY_ROW` toàn cục.
5. Xoá `tests/test_zz_kd_tmp.py`.
