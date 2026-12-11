# Kiểm duyệt 2026-12-11

Tôi chỉ đọc: code ở project (diff chưa commit), MCP `scores`, `grid_check`, `print_review` và `aop_view` (nền white, scale 10–11, `seams=true`). Tôi không sửa mẫu nào và không gọi AI.
Chưa chạy được pytest: phiên này không có `pytest` trong PATH, còn `.venv/bin/pytest` thì phải chờ duyệt.

## Phần A — code (BODY_CYL / col_form): **FAIL**

Phần lõi làm đúng việc của nó: gen0058 F (lưới máy) cho `col_form` 0.6. Lỗi nằm ở bộ đo và ở các nhánh biên.

1. **major — `col_form` bỏ qua cột chia không đều** (`fullprint/checks.py:555-583`).
   - Hàm coi mọi ô lưới có cùng bề rộng trên template. Lưới đã lưu có `us`/`vs` (sau `grid_edit` bend/spread/dome trên khối < 16 ô, hoặc sau khi chèn đường lưới trong UI) thì sai giả định này: `service._spaced` chỉ đặt `grid_spacing`, còn `col_form` không đọc nó.
   - Ví dụ lỗi: chèn thêm cột ở giữa thân (ô giữa còn ½ bề rộng). Ô giữa trên ảnh hẹp lại, tỉ số sườn/giữa tăng gấp đôi, nên lưới tròn đúng (0.6) bị báo phẳng (1.2). Ngược lại, chèn cột ở sườn thì lưới phẳng được báo là tròn.
   - `row_even` có cùng lỗi.
2. **major — túi kangaroo / dây mũ làm sai số đo** (`checks.py:573-578`).
   - `wd` chỉ giữ cặp nút nằm trong mask rồi **nối các ô còn lại**. Dải hàng 0.5–0.85 trùng đúng chỗ túi, nên ô "giữa" thực ra là ô sát mép túi, và "sườn" có thể là ô cạnh dây hoặc tay che.
   - Đo thật: gen0023e6cd6c F (lưới máy) cho `col_form` 1.04 nhưng chỉ trên **6 hàng**, và mảnh bị báo "thân in phẳng". Không phân biệt được đây là lỗi thật hay do túi.
   - Cần chia `wd` theo đoạn liền và chỉ lấy sườn ở hai đầu đoạn chạm viền ngoài.
3. **major — hướng dẫn sai khi lưới đã là lưới máy** (`checks.py:736-737`).
   - Lỗi luôn kèm câu "grid_reset về lưới máy", kể cả khi `saved:false`.
   - gen0059 B (lưới máy) bị `col_form` 0.99 và nhận đúng câu đó: agent được bảo làm một việc không đổi được gì.
   - Thêm nữa, mọi thân mà `body_harmonic_fit` trả None (thiếu mốc) đều rơi về lưới phẳng, nên đều bị báo kèm câu này.
4. **major — ngưỡng 0.9 quá sát lưới máy và không có cận dưới** (`checks.py:549`).
   - Lưới máy đo được 0.52–0.85, lưới phẳng 1.03, lưới người làm 0.29–0.66. Một lưới ở 0.88 (gần như phẳng) vẫn đạt.
   - Ép sườn quá tay (0.1) cũng đạt, vì bộ đo bóp chỉ bắt ô < ¼ diện tích.
   - Đề xuất: đo lại 30 thân, đặt ngưỡng khoảng 0.8. Thêm cận dưới, hoặc so với kỳ vọng hình trụ theo bề rộng ảnh.
5. **minor/major — nhánh `ramp=None` làm ngược ý định** (`printfile.py:1807-1808`).
   - Khi `y_ap <= y_nk + 4`, `ramp=None`, và `_cyl_unwrap` hiểu None là unwrap toàn phần, kể cả vai. Đây chính là trường hợp comment ở dòng 1697-1698 nói làm vai vểnh (24–40 px).
   - Ví dụ lỗi: mốc cổ nằm thấp (đáy chữ V của mũ trên B, hoặc cổ chữ V sâu) hoặc mốc nách bị kéo lên (tay giơ), đến mức trung bình nách không thấp hơn đáy cổ.
   - Chỗ thoái hoá nên tắt unwrap (`wphoto = photo`) chứ không bật toàn phần.
6. **minor — thân xoay ~20°** (`printfile.py:1728-1733`).
   - Tâm trụ lấy theo tâm bóng áo, và hai sườn bị ép đối xứng. Thân xoay (gen0031, gen0034) có một sườn gần máy ảnh, đáng lẽ rộng.
   - `col_form` lấy trung bình hai sườn nên không bắt được lỗi lệch này. Không có test cho trường hợp này.
7. **minor — framed hem** (`checks.py:563-565, 572`).
   - Nút nằm ngoài ảnh bị kẹp về hàng `h-1`. Mép dưới ảnh thuộc mask, nên các hàng ngoài khung được tính là "on", và dải 0.5–0.85 trượt xuống phần lưới ngoại suy.
8. **minor — `grid_auto` không đo `col_form`** (`service.py:1767, 1787, 1800`).
   - Có hai chỗ: B được đo với `body=front` (False), còn các lượt snap/cover được nhận chỉ theo `seam_to_edge` mà không có `body`. Một lượt snap làm phẳng cột sườn vẫn được giữ, chỉ bị bắt sau đó ở bước `kept_previous`.
9. **minor — test thiếu** (`tests/test_body_form.py`).
   - Test 1 chỉ dùng lưới tổng hợp, mọi nút đều trong mask, không có ô bị đường may cắt.
   - Test 2 gọi `grid_check` mà không có `body=True`, nên không đi qua `col_form` trong `grid_check`/`score_grid`.
   - Không có ca B (mặt sau), hoodie (mũ, túi), framed hem, nách ẩn (`HIDDEN_ARMHOLE_MIRROR`), `ramp=None`, hay lưới có `us`/`vs`.
10. **minor — `scripts/split_gold.py`**.
    - `seams` (dòng 87-93) bỏ im lặng những cặp viền chỉ có ở bản người sửa (bản dựng thiếu hẳn đường giáp), nên độ lệch bị báo thấp.
    - Khoảng cách chỉ đo một chiều (người → máy); viền thừa ở bản dựng không được tính.
    - Ngoài hai điểm này, script chỉ đọc, không thấy lỗi chạy.

## Phần B1 — gen0058441f8e (áo thun mặt trước): **FAIL**

Điểm: white 100, split 100 (F 100, L 99, R 98, collar 99), reference 100 (F/L/R đều skip), fit 77.

1. **blocker — F `shoulder_wing`**: hàng vai dốc ngược 40 px quanh (865, 557), share 0.088. Lưới máy (`saved:false`). `print_review` thấy vết bóp ở 4 góc vai: 168, 122, 119 và 75 px (hộp [849,539,882,568], [241,536,265,559], [834,568,857,599], [249,561,277,587]). Đây là lỗi lưới máy, không phải do BODY_CYL (vòng 58 trước đó đã thấy).
2. **major — nách F|R lệch rãnh ảnh**: ở x 280–284, y 640–675, viền nằm trên nét chỉ Codex. Rãnh đặt lại trên ảnh (seated, màu cam) nằm ở x 273–278, tức lệch 4–6 px. `off_seam` không báo vì viền nằm trên **một trong hai** đường. Đây đúng là kiểu lỗi nách 4–7 px mà gold của người dùng đã chỉ ra.
3. **major — nách F|L không kiểm chứng được** (x 825–835, y 640–730): vải trắng trên ảnh trắng không có rãnh nào nhìn thấy, viền chỉ bám nét Codex. Điểm split 100 ở đoạn này không chứng minh gì.
4. **minor — `sides.run` 5.9 px ở (266, 544)**, đỉnh vai phải: sát ngưỡng `RUN_FAIL` 6. `top-left` p90 6.5 px.
5. **minor — bo cổ**: viền collar|F ở y 569–577 chỉ dựa vào nét Codex, ảnh trắng ở đó không có rãnh. Bề rộng bo 32–37 px là hợp lý nhưng chưa kiểm chứng được.
6. Đạt: L/R 100, cổ 100, không gập, không soi gương. `col_form` 0.6, `row_even` 1.1, `neck_pull` −0.028.

## Phần B2 — gen0059a75e75 (hoodie mặt sau): **FAIL**

Điểm: white 100, split 100 (cuff 97), reference 100 (B/L/R đều skip), fit 0.

1. **blocker — B 0 (lưới máy)**:
   - Hàng vai B27–B33 bị ghim vào mép chữ V của mũ, quấn chéo quanh nó (cụm bóp 10.9k px, hộp [302,474,824,723]).
   - Hàng B111–B129 dồn vào ~60 px trên gấu.
   - Hai góc gấu rách và quạt: 1052 px ([257,1239,346,1334]) và 1037 px ([739,1240,846,1329]), giãn 3.3k / 4.0k px.
   - `row_even` 1.68, `neck_pull` −0.247, squash 10.96, 2 ô gập ở c0/c29 r1.
   - Lỗi đã biết, chưa sửa: B hoodie mặt sau cần thả mép giáp mũ.
2. **blocker — hood 0**: đo theo khung (`target: box`), lệch 20.6 px, cạnh bottom-left 84 px. Bản in H14–H55 nằm thẳng đứng như một tấm phẳng phủ cả mũ. Chưa có cách ghép mũ (chờ người dùng chốt).
3. **major — nách B|L và B|R không có nét chỉ Codex**: trong hộp [240,700,330,790] chỉ có 8 px nét để đo, trong hộp [730,760,820,850] là 0 px. `off_seam` vì thế mù với hai nách này, nên split 100 không nói gì về nách.
   - Bằng mắt: viền B|L ở x 305–322 nằm ở mép phải của nếp bóng tối, cách vệt tối nhất 3–5 px.
   - Viền B|R ở x 783–793 nằm trên vải sáng, cách mép bóng 1–3 px.
4. **major — cuffL không đạt**: coverage 0.989 (80 px không có hình in), 2 ô gập. cuffR cũng có 2 ô gập nhưng vẫn đạt.
5. **minor — mép mũ|B ở đáy chữ V** (x 555–580, y 705–712): dải viền sáng của mép mũ nằm dưới đường giáp 2–4 px, tức đang thuộc B.
6. **minor — reference 100 dù cả B/L/R đều skip**: bước này không đóng góp gì. Lý do skip của B nêu đúng là mốc nách máy sai.
7. **minor — câu `col_form` sai hướng dẫn trên B** (xem A3).

## Quy trình

- Cả hai mẫu đều có `reference` 100 dù không nhãn nào được dùng. Điểm bước này đang đo "đã ghi quyết định" chứ không đo chất lượng.
- Hai vòng liền (58, 59) nách đều chỉ được kiểm bằng nét Codex. Trên áo trắng hoặc mặt sau không có nét, bước split không có chuẩn nào để đo nách.

## Sửa gì trước

1. `col_form`: đọc `us`/`vs` của lưới; chia `wd` theo đoạn liền (túi, dây, tay); viết lại thông báo theo `saved` (lưới máy thì báo not ok + agent_feedback, đừng bảo `grid_reset`). Kèm test fail trên code cũ cho cả ba điểm.
2. `printfile.py:1807`: khi chỗ thoái hoá thì tắt unwrap thay vì unwrap toàn phần. Kèm test với mốc cổ thấp hơn nách.
3. Đo lại `COL_FORM_FAIL` trên 30 thân và thêm cận dưới.
4. Lưới máy B của hoodie mặt sau (thả mép giáp mũ) và `shoulder_wing` của F áo thun nhìn thẳng (gen0058).
5. Bộ đo nách khi thiếu nét Codex (tiên nghiệm hình học nách, đã có trong hướng đi ở ghi chú vòng 58).
